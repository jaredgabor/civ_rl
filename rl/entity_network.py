"""Relation-biased entity transformer and shared candidate scorer."""

from __future__ import annotations

import math

import torch
from torch import nn

from rl.candidates import DESCRIPTOR_SIZE
from rl.entity_observation import (
    CITY_FEATURE_SIZE,
    CUBE_DIRECTIONS,
    GLOBAL_FEATURE_SIZE,
    MATCH_CITY_FEATURE_SIZE,
    MATCH_GLOBAL_FEATURE_SIZE,
    MATCH_UNIT_FEATURE_SIZE,
    MAX_CITIES,
    MAX_CUBE_COORD,
    MAX_TILES,
    MAX_UNITS,
    TILE_FEATURE_SIZE,
    TOKEN_CAPACITY,
    UNIT_FEATURE_SIZE,
)

MODEL_WIDTH = 64
ACTION_WIDTH = 32
FEED_FORWARD_WIDTH = 128
ATTENTION_HEADS = 4
HEAD_WIDTH = MODEL_WIDTH // ATTENTION_HEADS
EXPECTED_ENTITY_PARAMETER_COUNT = 128_534


def _distance_buckets(distance: torch.Tensor, spatial: torch.Tensor) -> torch.Tensor:
    buckets = torch.full_like(distance, 8)
    for value in range(5):
        buckets = torch.where(spatial & (distance == value), value, buckets)
    buckets = torch.where(spatial & (distance >= 5) & (distance <= 7), 5, buckets)
    buckets = torch.where(spatial & (distance >= 8) & (distance <= 11), 6, buckets)
    return torch.where(spatial & (distance >= 12), 7, buckets)


class RelationBias(nn.Module):
    """Turn exact geometry and entity relationships into per-head score biases."""

    def __init__(self, heads: int = ATTENTION_HEADS) -> None:
        super().__init__()
        self.heads = heads
        self.delta = nn.ModuleList(
            nn.Embedding(2 * MAX_CUBE_COORD + 1, heads) for _ in range(3)
        )
        self.distance = nn.Embedding(9, heads)
        self.spatial = nn.Embedding(2, heads)
        self.same_tile = nn.Embedding(2, heads)
        self.adjacent = nn.Embedding(2, heads)
        self.category_pair = nn.Embedding(16, heads)
        self.owner_relation = nn.Embedding(3, heads)
        self.river_crossing = nn.Embedding(2, heads)

    def forward(
        self,
        source_coordinates: torch.Tensor,
        source_categories: torch.Tensor,
        source_owners: torch.Tensor,
        source_spatial: torch.Tensor,
        source_rivers: torch.Tensor,
        target_coordinates: torch.Tensor,
        target_categories: torch.Tensor,
        target_owners: torch.Tensor,
        target_spatial: torch.Tensor,
    ) -> torch.Tensor:
        delta = target_coordinates[:, None, :, :] - source_coordinates[:, :, None, :]
        spatial = source_spatial[:, :, None] & target_spatial[:, None, :]
        if torch.any(spatial.unsqueeze(-1) & (delta.abs() > MAX_CUBE_COORD)):
            raise ValueError("cube displacement exceeds the entity contract")
        safe_delta = torch.where(spatial.unsqueeze(-1), delta, torch.zeros_like(delta))
        distance = safe_delta.abs().amax(dim=-1)
        result = self.spatial(spatial.long())
        for axis in range(3):
            result = result + self.delta[axis](safe_delta[..., axis] + MAX_CUBE_COORD)
        result = result + self.distance(_distance_buckets(distance, spatial))
        result = result + self.same_tile((spatial & (distance == 0)).long())
        adjacent = spatial & (distance == 1)
        result = result + self.adjacent(adjacent.long())
        category_pair = (
            source_categories[:, :, None] * 4 + target_categories[:, None, :]
        )
        result = result + self.category_pair(category_pair)
        source_owner = source_owners[:, :, None]
        target_owner = target_owners[:, None, :]
        owned = (source_owner > 0) & (target_owner > 0)
        owner_relation = torch.where(
            owned,
            torch.where(source_owner == target_owner, 1, 2),
            0,
        )
        result = result + self.owner_relation(owner_relation)
        river = torch.zeros_like(adjacent)
        for direction, cube_delta in enumerate(CUBE_DIRECTIONS):
            matches = adjacent & torch.all(
                safe_delta == safe_delta.new_tensor(cube_delta), dim=-1
            )
            river = river | (matches & source_rivers[:, :, None, direction].bool())
        result = result + self.river_crossing(river.long())
        return result.permute(0, 3, 1, 2)


class RelationAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Linear(MODEL_WIDTH, MODEL_WIDTH)
        self.key = nn.Linear(MODEL_WIDTH, MODEL_WIDTH)
        self.value = nn.Linear(MODEL_WIDTH, MODEL_WIDTH)
        self.output = nn.Linear(MODEL_WIDTH, MODEL_WIDTH)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_mask: torch.Tensor,
        query_mask: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        batch, query_count, _ = query.shape
        key_count = key_value.shape[1]
        q = (
            self.query(query)
            .view(batch, query_count, ATTENTION_HEADS, HEAD_WIDTH)
            .transpose(1, 2)
        )
        k = (
            self.key(key_value)
            .view(batch, key_count, ATTENTION_HEADS, HEAD_WIDTH)
            .transpose(1, 2)
        )
        v = (
            self.value(key_value)
            .view(batch, key_count, ATTENTION_HEADS, HEAD_WIDTH)
            .transpose(1, 2)
        )
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(HEAD_WIDTH)
        scores = scores + bias
        scores = scores.masked_fill(
            ~key_mask[:, None, None, :], torch.finfo(scores.dtype).min
        )
        weights = torch.softmax(scores, dim=-1)
        attended = (
            torch.matmul(weights, v)
            .transpose(1, 2)
            .reshape(batch, query_count, MODEL_WIDTH)
        )
        return self.output(attended) * query_mask[:, :, None]


class EntityBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(MODEL_WIDTH)
        self.attention = RelationAttention()
        self.feed_forward_norm = nn.LayerNorm(MODEL_WIDTH)
        self.feed_forward = nn.Sequential(
            nn.Linear(MODEL_WIDTH, FEED_FORWARD_WIDTH),
            nn.GELU(),
            nn.Linear(FEED_FORWARD_WIDTH, MODEL_WIDTH),
        )

    def forward(self, tokens, mask, bias):
        normalized = self.attention_norm(tokens)
        tokens = tokens + self.attention(normalized, normalized, mask, mask, bias)
        tokens = (
            tokens
            + self.feed_forward(self.feed_forward_norm(tokens)) * mask[:, :, None]
        )
        return tokens * mask[:, :, None]


class EntityAttentionNetwork(nn.Module):
    """Encode state entities jointly, then score each legal action independently."""

    def __init__(self, feature_schema: str = "legacy") -> None:
        super().__init__()
        if feature_schema not in ("legacy", "match"):
            raise ValueError("unknown entity feature schema")
        self.feature_schema = feature_schema
        self.unit_feature_size = (
            MATCH_UNIT_FEATURE_SIZE if feature_schema == "match" else UNIT_FEATURE_SIZE
        )
        self.city_feature_size = (
            MATCH_CITY_FEATURE_SIZE if feature_schema == "match" else CITY_FEATURE_SIZE
        )
        self.global_feature_size = (
            MATCH_GLOBAL_FEATURE_SIZE
            if feature_schema == "match"
            else GLOBAL_FEATURE_SIZE
        )
        self.tile_projection = nn.Linear(TILE_FEATURE_SIZE, MODEL_WIDTH)
        self.unit_projection = nn.Linear(self.unit_feature_size, MODEL_WIDTH)
        self.city_projection = nn.Linear(self.city_feature_size, MODEL_WIDTH)
        self.global_projection = nn.Linear(self.global_feature_size, MODEL_WIDTH)
        self.tile_norm = nn.LayerNorm(MODEL_WIDTH)
        self.unit_norm = nn.LayerNorm(MODEL_WIDTH)
        self.city_norm = nn.LayerNorm(MODEL_WIDTH)
        self.global_norm = nn.LayerNorm(MODEL_WIDTH)
        self.category_embedding = nn.Embedding(4, MODEL_WIDTH)
        self.relations = RelationBias()
        self.blocks = nn.ModuleList((EntityBlock(), EntityBlock()))
        self.action_encoder = nn.Sequential(
            nn.Linear(DESCRIPTOR_SIZE, ACTION_WIDTH), nn.Tanh()
        )
        self.null_actor = nn.Parameter(torch.empty(MODEL_WIDTH))
        self.null_subject = nn.Parameter(torch.empty(MODEL_WIDTH))
        self.action_query = nn.Linear(ACTION_WIDTH + 3 * MODEL_WIDTH, MODEL_WIDTH)
        self.cross_norm = nn.LayerNorm(MODEL_WIDTH)
        self.cross_attention = RelationAttention()
        self.scorer = nn.Sequential(
            nn.Linear(ACTION_WIDTH + 4 * MODEL_WIDTH, MODEL_WIDTH),
            nn.Tanh(),
            nn.Linear(MODEL_WIDTH, 1),
        )
        self.critic = nn.Sequential(
            nn.Linear(MODEL_WIDTH, MODEL_WIDTH), nn.Tanh(), nn.Linear(MODEL_WIDTH, 1)
        )
        self._initialize()

    def _initialize(self) -> None:
        hidden = math.sqrt(2)
        for module in (
            self.tile_projection,
            self.unit_projection,
            self.city_projection,
            self.global_projection,
            self.action_encoder[0],
            self.action_query,
            self.scorer[0],
            self.critic[0],
        ):
            nn.init.orthogonal_(module.weight, gain=hidden)
            nn.init.zeros_(module.bias)
        for attention in [
            *(block.attention for block in self.blocks),
            self.cross_attention,
        ]:
            for linear in (
                attention.query,
                attention.key,
                attention.value,
                attention.output,
            ):
                nn.init.xavier_uniform_(linear.weight)
                nn.init.zeros_(linear.bias)
        for block in self.blocks:
            for linear in (block.feed_forward[0], block.feed_forward[2]):
                nn.init.xavier_uniform_(linear.weight)
                nn.init.zeros_(linear.bias)
        for module in self.modules():
            if isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
        nn.init.normal_(self.null_actor, std=0.02)
        nn.init.normal_(self.null_subject, std=0.02)
        nn.init.orthogonal_(self.scorer[2].weight, gain=0.01)
        nn.init.zeros_(self.scorer[2].bias)
        nn.init.orthogonal_(self.critic[2].weight, gain=1.0)
        nn.init.zeros_(self.critic[2].bias)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    @staticmethod
    def _required(
        observation: dict[str, torch.Tensor], name: str, shape: tuple[int, ...]
    ):
        if name not in observation:
            raise ValueError(f"entity observation is missing {name}")
        value = observation[name]
        if value.ndim != len(shape) + 1 or tuple(value.shape[1:]) != shape:
            raise ValueError(
                f"{name} must have batched shape [B, {', '.join(map(str, shape))}]"
            )
        return value

    @staticmethod
    def _packing_indices(mask: torch.Tensor):
        counts = mask.sum(dim=1).long()
        length = int(counts.max().item())
        indices = torch.zeros(
            (mask.shape[0], length), dtype=torch.long, device=mask.device
        )
        for batch_index, count in enumerate(counts.tolist()):
            if count:
                indices[batch_index, :count] = torch.nonzero(
                    mask[batch_index], as_tuple=False
                ).flatten()
        packed_mask = (
            torch.arange(length, device=mask.device)[None, :] < counts[:, None]
        )
        return indices, packed_mask, counts

    @staticmethod
    def _gather_rows(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        suffix = values.shape[2:]
        view = indices.shape + (1,) * len(suffix)
        expanded = indices.view(view).expand(indices.shape + suffix)
        return torch.gather(values, 1, expanded)

    def _tokens(self, observation: dict[str, torch.Tensor]):
        raw_tiles = self._required(
            observation, "tile_features", (MAX_TILES, TILE_FEATURE_SIZE)
        ).float()
        raw_units = self._required(
            observation, "unit_features", (MAX_UNITS, self.unit_feature_size)
        ).float()
        raw_cities = self._required(
            observation, "city_features", (MAX_CITIES, self.city_feature_size)
        ).float()
        global_features = self._required(
            observation, "global_features", (self.global_feature_size,)
        ).float()
        tile_mask = self._required(observation, "tile_mask", (MAX_TILES,)).bool()
        unit_mask = self._required(observation, "unit_mask", (MAX_UNITS,)).bool()
        city_mask = self._required(observation, "city_mask", (MAX_CITIES,)).bool()
        batch = raw_tiles.shape[0]
        device = raw_tiles.device
        tile_indices, packed_tile_mask, tile_counts = self._packing_indices(tile_mask)
        unit_indices, packed_unit_mask, unit_counts = self._packing_indices(unit_mask)
        city_indices, packed_city_mask, city_counts = self._packing_indices(city_mask)
        tiles = self._gather_rows(raw_tiles, tile_indices)
        units = self._gather_rows(raw_units, unit_indices)
        cities = self._gather_rows(raw_cities, city_indices)
        tile_coordinates = self._gather_rows(
            self._required(observation, "tile_coordinates", (MAX_TILES, 3)).long(),
            tile_indices,
        )
        unit_coordinates = self._gather_rows(
            self._required(observation, "unit_coordinates", (MAX_UNITS, 3)).long(),
            unit_indices,
        )
        city_coordinates = self._gather_rows(
            self._required(observation, "city_coordinates", (MAX_CITIES, 3)).long(),
            city_indices,
        )
        unit_owners = self._gather_rows(
            self._required(observation, "unit_owners", (MAX_UNITS,)).long(),
            unit_indices,
        )
        city_owners = self._gather_rows(
            self._required(observation, "city_owners", (MAX_CITIES,)).long(),
            city_indices,
        )
        global_mask = torch.ones((batch, 1), dtype=torch.bool, device=device)
        mask = torch.cat(
            (global_mask, packed_tile_mask, packed_unit_mask, packed_city_mask), dim=1
        )
        tile_length = tile_indices.shape[1]
        unit_length = unit_indices.shape[1]
        city_length = city_indices.shape[1]
        categories = torch.cat(
            (
                torch.zeros((batch, 1), dtype=torch.long, device=device),
                torch.ones((batch, tile_length), dtype=torch.long, device=device),
                torch.full((batch, unit_length), 2, dtype=torch.long, device=device),
                torch.full((batch, city_length), 3, dtype=torch.long, device=device),
            ),
            dim=1,
        )
        tokens = torch.cat(
            (
                self.global_norm(self.global_projection(global_features))[:, None, :],
                self.tile_norm(self.tile_projection(tiles)),
                self.unit_norm(self.unit_projection(units)),
                self.city_norm(self.city_projection(cities)),
            ),
            dim=1,
        ) + self.category_embedding(categories)
        coordinates = torch.cat(
            (
                torch.zeros((batch, 1, 3), dtype=torch.long, device=device),
                tile_coordinates,
                unit_coordinates,
                city_coordinates,
            ),
            dim=1,
        )
        owners = torch.cat(
            (
                torch.zeros((batch, 1 + tile_length), dtype=torch.long, device=device),
                unit_owners,
                city_owners,
            ),
            dim=1,
        )
        spatial = torch.cat(
            (
                torch.zeros_like(global_mask),
                packed_tile_mask,
                packed_unit_mask,
                packed_city_mask,
            ),
            dim=1,
        )
        coordinate_match = torch.all(
            coordinates[:, :, None, :] == tile_coordinates[:, None, :, :], dim=-1
        )
        coordinate_match = (
            coordinate_match & spatial[:, :, None] & packed_tile_mask[:, None, :]
        )
        rivers = torch.einsum(
            "bqt,btd->bqd", coordinate_match.float(), tiles[:, :, 11:17]
        )
        bias = self.relations(
            coordinates,
            categories,
            owners,
            spatial,
            rivers,
            coordinates,
            categories,
            owners,
            spatial,
        )
        for block in self.blocks:
            tokens = block(tokens, mask, bias)
        reference_map = torch.full(
            (batch, TOKEN_CAPACITY), -1, dtype=torch.long, device=device
        )
        reference_map[:, 0] = 0
        starts = (1, 1 + tile_length, 1 + tile_length + unit_length)
        offsets = (1, 1 + MAX_TILES, 1 + MAX_TILES + MAX_UNITS)
        for batch_index in range(batch):
            for indices, counts, start, offset in zip(
                (tile_indices, unit_indices, city_indices),
                (tile_counts, unit_counts, city_counts),
                starts,
                offsets,
                strict=True,
            ):
                count = int(counts[batch_index].item())
                old = indices[batch_index, :count] + offset
                reference_map[batch_index, old] = torch.arange(
                    start, start + count, device=device
                )
        return (
            tokens,
            mask,
            coordinates,
            categories,
            owners,
            spatial,
            rivers,
            reference_map,
        )

    @staticmethod
    def _gather(
        tokens: torch.Tensor,
        references: torch.Tensor,
        null: torch.Tensor,
        token_mask: torch.Tensor,
    ):
        if torch.any((references < -1) | (references >= tokens.shape[1])):
            raise ValueError("candidate reference is outside the token contract")
        present = references >= 0
        safe = references.clamp(min=0)
        gathered_mask = torch.gather(token_mask, 1, safe)
        if torch.any(present & ~gathered_mask):
            raise ValueError("candidate reference points to a padded token")
        gathered = torch.gather(
            tokens, 1, safe[:, :, None].expand(-1, -1, tokens.shape[-1])
        )
        return (
            torch.where(present[:, :, None], gathered, null[None, None, :]),
            present,
            safe,
        )

    def encode_state(self, observation: dict[str, torch.Tensor]):
        return self._tokens(observation)

    def predict_values(self, observation: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens, *_ = self._tokens(observation)
        return self.critic(tokens[:, 0])

    def forward(
        self, observation: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        (
            tokens,
            token_mask,
            coordinates,
            categories,
            owners,
            spatial,
            rivers,
            reference_map,
        ) = self._tokens(observation)
        raw_candidate_features = self._required(
            observation, "candidate_features", (256, DESCRIPTOR_SIZE)
        ).float()
        raw_candidate_mask = self._required(
            observation, "candidate_mask", (256,)
        ).bool()
        raw_references = self._required(observation, "candidate_refs", (256, 2)).long()
        candidate_indices, candidate_mask, candidate_counts = self._packing_indices(
            raw_candidate_mask
        )
        candidate_features = self._gather_rows(
            raw_candidate_features, candidate_indices
        )
        old_references = self._gather_rows(raw_references, candidate_indices)
        if torch.any(
            candidate_mask[:, :, None]
            & ((old_references < -1) | (old_references >= TOKEN_CAPACITY))
        ):
            raise ValueError("candidate reference is outside the token contract")
        old_present = old_references >= 0
        old_safe = old_references.clamp(min=0)
        references = torch.gather(
            reference_map[:, None, :].expand(-1, candidate_indices.shape[1], -1),
            2,
            old_safe,
        )
        if torch.any(candidate_mask[:, :, None] & old_present & (references < 0)):
            raise ValueError("candidate reference points to a padded token")
        references = torch.where(old_present, references, -1)
        actor, actor_present, actor_safe = self._gather(
            tokens, references[..., 0], self.null_actor, token_mask
        )
        subject, subject_present, subject_safe = self._gather(
            tokens, references[..., 1], self.null_subject, token_mask
        )
        action = self.action_encoder(candidate_features)
        candidate_length = candidate_indices.shape[1]
        global_token = tokens[:, :1].expand(-1, candidate_length, -1)
        query = self.action_query(
            torch.cat((action, actor, subject, global_token), dim=-1)
        )

        def anchor(values, safe, present):
            gathered = torch.gather(
                values, 1, safe[:, :, None].expand(-1, -1, values.shape[-1])
            )
            return torch.where(
                present[:, :, None], gathered, torch.zeros_like(gathered)
            )

        def anchor_scalar(values, safe, present):
            gathered = torch.gather(values, 1, safe)
            return torch.where(present, gathered, torch.zeros_like(gathered))

        cross_bias = torch.zeros(
            (
                tokens.shape[0],
                ATTENTION_HEADS,
                candidate_length,
                tokens.shape[1],
            ),
            dtype=tokens.dtype,
            device=tokens.device,
        )
        for present, safe in (
            (actor_present, actor_safe),
            (subject_present, subject_safe),
        ):
            relation = self.relations(
                anchor(coordinates, safe, present),
                anchor_scalar(categories, safe, present),
                anchor_scalar(owners, safe, present),
                present,
                anchor(rivers, safe, present),
                coordinates,
                categories,
                owners,
                spatial,
            )
            cross_bias = cross_bias + relation * present[:, None, :, None]
        attended = self.cross_attention(
            self.cross_norm(query), tokens, token_mask, candidate_mask, cross_bias
        )
        packed_logits = self.scorer(
            torch.cat((action, actor, subject, global_token, attended), dim=-1)
        ).squeeze(-1)
        logits = packed_logits.new_zeros((tokens.shape[0], 256))
        for batch_index, count in enumerate(candidate_counts.tolist()):
            logits[batch_index, candidate_indices[batch_index, :count]] = packed_logits[
                batch_index, :count
            ]
        values = self.critic(tokens[:, 0])
        return logits, values
