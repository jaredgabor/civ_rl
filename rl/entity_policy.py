"""MaskablePPO adapter for the raw entity-attention observation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from gymnasium import spaces
from sb3_contrib.common.maskable.distributions import MaskableDistribution
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from rl.candidates import DEFAULT_CANDIDATE_CAPACITY
from rl.entity_network import EntityAttentionNetwork


class EntityStateExtractor(BaseFeaturesExtractor):
    """Parameter-free SB3 compatibility extractor; policy consumes the raw Dict."""

    def __init__(self, observation_space: spaces.Dict) -> None:
        super().__init__(
            observation_space,
            features_dim=observation_space["global_features"].shape[0],
        )

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        return observations["global_features"].float()


class EntityAttentionActorCriticPolicy(MaskableActorCriticPolicy):
    """Raw-Dict adapter around the shared entity-attention scorer and critic."""

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Callable[[float], float],
        *,
        candidate_capacity: int = DEFAULT_CANDIDATE_CAPACITY,
        net_arch: list[int] | dict[str, list[int]] | None = None,
        activation_fn: type[nn.Module] = nn.Tanh,
        ortho_init: bool = False,
        features_extractor_class: type[BaseFeaturesExtractor] = EntityStateExtractor,
        features_extractor_kwargs: dict[str, Any] | None = None,
        share_features_extractor: bool = True,
        normalize_images: bool = True,
        optimizer_class: type[torch.optim.Optimizer] = torch.optim.Adam,
        optimizer_kwargs: dict[str, Any] | None = None,
        feature_schema: str = "legacy",
    ) -> None:
        if not isinstance(observation_space, spaces.Dict):
            raise ValueError(
                "entity attention policy requires a Dict observation space"
            )
        if not isinstance(action_space, spaces.Discrete):
            raise ValueError("entity attention policy requires a Discrete action space")
        if action_space.n != candidate_capacity or candidate_capacity != 256:
            raise ValueError("entity attention policy requires candidate capacity 256")
        if net_arch not in (None, []):
            raise ValueError("entity attention policy uses its fixed architecture")
        if activation_fn is not nn.Tanh or ortho_init or not share_features_extractor:
            raise ValueError(
                "entity attention policy architecture settings are versioned"
            )
        if features_extractor_class is not EntityStateExtractor:
            raise ValueError("entity attention policy cannot consume a flattened Dict")
        if feature_schema not in ("legacy", "match"):
            raise ValueError("unknown entity feature schema")
        self.feature_schema = feature_schema
        self.candidate_capacity = candidate_capacity
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch=[],
            activation_fn=nn.Tanh,
            ortho_init=False,
            features_extractor_class=EntityStateExtractor,
            features_extractor_kwargs=features_extractor_kwargs,
            share_features_extractor=True,
            normalize_images=normalize_images,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
        )

    def _build(self, lr_schedule: Callable[[float], float]) -> None:
        self.network = EntityAttentionNetwork(self.feature_schema)
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(
            candidate_capacity=self.candidate_capacity,
            feature_schema=self.feature_schema,
        )
        return data

    def _inputs(self, observation: dict[str, torch.Tensor]):
        if not isinstance(observation, dict) or not {
            "global_features",
            "candidate_features",
            "candidate_refs",
            "candidate_mask",
        } <= set(observation):
            raise ValueError("entity attention policy requires the complete raw Dict")
        return observation, observation["candidate_mask"].bool()

    def _masks(self, observation_mask, action_masks, *, require_live: bool):
        mask = observation_mask.reshape(-1, self.candidate_capacity).bool()
        if action_masks is not None:
            supplied = (
                torch.as_tensor(action_masks, device=mask.device)
                .reshape(-1, self.candidate_capacity)
                .bool()
            )
            if supplied.shape != mask.shape or not torch.equal(supplied, mask):
                raise ValueError("stored action mask differs from observation mask")
        if require_live and not torch.all(mask.any(dim=1)):
            raise ValueError("cannot construct an actor distribution for an empty list")
        return mask

    def _distribution(self, observation, action_masks):
        raw, observation_mask = self._inputs(observation)
        masks = self._masks(observation_mask, action_masks, require_live=True)
        logits, values = self.network(raw)
        distribution = self.action_dist.proba_distribution(action_logits=logits)
        distribution.apply_masking(masks)
        return distribution, values

    def forward(self, obs, deterministic=False, action_masks=None):
        distribution, values = self._distribution(obs, action_masks)
        actions = distribution.get_actions(deterministic=deterministic)
        return actions.reshape((-1,)), values, distribution.log_prob(actions)

    def get_distribution(self, obs, action_masks=None) -> MaskableDistribution:
        return self._distribution(obs, action_masks)[0]

    def evaluate_actions(self, obs, actions, action_masks=None):
        distribution, values = self._distribution(obs, action_masks)
        actions = actions.long().flatten()
        return values, distribution.log_prob(actions), distribution.entropy()

    def predict_values(self, obs):
        if not isinstance(obs, dict) or "global_features" not in obs:
            raise ValueError("entity value prediction requires a raw entity Dict")
        return self.network.predict_values(obs)
