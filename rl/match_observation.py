"""Versioned relative observation boundary for two-sided general matches."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces

from engine.game import Game
from engine.matches import MatchSpec
from engine.types import Owner
from rl.candidates import ACTION_KEY_SIZE, DEFAULT_CANDIDATE_CAPACITY, DESCRIPTOR_SIZE
from rl.entity_observation import (
    CITY_FEATURE_SIZE,
    GLOBAL_FEATURE_SIZE,
    MATCH_CITY_FEATURE_SIZE,
    MATCH_ENTITY_SCHEMA_VERSION,
    MATCH_ENTITY_SNAPSHOT_VERSION,
    MATCH_GLOBAL_FEATURE_SIZE,
    MATCH_UNIT_FEATURE_SIZE,
    MAX_BOARD_HEIGHT,
    MAX_BOARD_WIDTH,
    MAX_CITIES,
    MAX_CUBE_COORD,
    MAX_TILES,
    MAX_UNITS,
    TILE_FEATURE_SIZE,
    TOKEN_CAPACITY,
    UNIT_FEATURE_SIZE,
    EntityCandidateSnapshot,
    build_entity_candidate_snapshot,
)
from rl.match_rewards import MATCH_REWARD_VERSION

MATCH_OBSERVATION_VERSION = 1
MATCH_CONVERSION_VERSION = 1


def match_contract_versions() -> dict[str, int]:
    return {
        "observation": MATCH_OBSERVATION_VERSION,
        "entity_schema": MATCH_ENTITY_SCHEMA_VERSION,
        "candidate_snapshot": MATCH_ENTITY_SNAPSHOT_VERSION,
        "reward": MATCH_REWARD_VERSION,
        "conversion": MATCH_CONVERSION_VERSION,
    }


def match_observation_space() -> spaces.Dict:
    def integer_box(low: int, high: int, shape: tuple[int, ...], dtype=np.int16):
        return spaces.Box(low, high, shape, dtype=dtype)

    capacity = DEFAULT_CANDIDATE_CAPACITY
    high = np.broadcast_to(
        np.asarray(
            [
                4,
                MAX_UNITS - 1,
                2,
                3,
                MAX_UNITS - 1,
                MAX_BOARD_HEIGHT - 1,
                MAX_BOARD_WIDTH - 1,
            ],
            dtype=np.int32,
        ),
        (capacity, ACTION_KEY_SIZE),
    ).copy()
    return spaces.Dict(
        {
            "tile_features": spaces.Box(
                -1, 1, (MAX_TILES, TILE_FEATURE_SIZE), dtype=np.float32
            ),
            "tile_coordinates": integer_box(
                -MAX_CUBE_COORD, MAX_CUBE_COORD, (MAX_TILES, 3)
            ),
            "tile_keys": integer_box(
                -1, max(MAX_BOARD_WIDTH, MAX_BOARD_HEIGHT) - 1, (MAX_TILES, 2)
            ),
            "tile_mask": spaces.MultiBinary(MAX_TILES),
            "unit_features": spaces.Box(
                -1, 1, (MAX_UNITS, MATCH_UNIT_FEATURE_SIZE), dtype=np.float32
            ),
            "unit_coordinates": integer_box(
                -MAX_CUBE_COORD, MAX_CUBE_COORD, (MAX_UNITS, 3)
            ),
            "unit_keys": integer_box(-1, MAX_UNITS - 1, (MAX_UNITS,)),
            "unit_owners": integer_box(0, 2, (MAX_UNITS,), dtype=np.int8),
            "unit_mask": spaces.MultiBinary(MAX_UNITS),
            "city_features": spaces.Box(
                -1, 1, (MAX_CITIES, MATCH_CITY_FEATURE_SIZE), dtype=np.float32
            ),
            "city_coordinates": integer_box(
                -MAX_CUBE_COORD, MAX_CUBE_COORD, (MAX_CITIES, 3)
            ),
            "city_keys": integer_box(-1, MAX_CITIES - 1, (MAX_CITIES,)),
            "city_owners": integer_box(0, 2, (MAX_CITIES,), dtype=np.int8),
            "city_mask": spaces.MultiBinary(MAX_CITIES),
            "global_features": spaces.Box(
                -1, 1, (MATCH_GLOBAL_FEATURE_SIZE,), dtype=np.float32
            ),
            "objective_ref": integer_box(-1, TOKEN_CAPACITY - 1, (1,)),
            "opponent_objective_ref": integer_box(-1, TOKEN_CAPACITY - 1, (1,)),
            "candidate_features": spaces.Box(
                -1, 1, (capacity, DESCRIPTOR_SIZE), dtype=np.float32
            ),
            "candidate_refs": integer_box(-1, TOKEN_CAPACITY - 1, (capacity, 2)),
            "candidate_keys": spaces.Box(
                np.full((capacity, ACTION_KEY_SIZE), -1, dtype=np.int32),
                high,
                dtype=np.int32,
            ),
            "candidate_mask": spaces.MultiBinary(capacity),
        }
    )


def build_match_decision(
    game: Game, *, episode_identity: str, perspective: Owner
) -> EntityCandidateSnapshot:
    if not isinstance(game.scenario, MatchSpec):
        raise ValueError("match observation needs a general match")
    return build_entity_candidate_snapshot(
        game,
        episode_identity=episode_identity,
        perspective=perspective,
    )


def decision_observation(decision: EntityCandidateSnapshot) -> dict[str, np.ndarray]:
    if decision.entities.schema_version != MATCH_ENTITY_SCHEMA_VERSION:
        raise ValueError("match decision has the wrong entity schema")
    arrays = {name: value.copy() for name, value in decision.entities.arrays().items()}
    count = decision.candidate_count
    capacity = DEFAULT_CANDIDATE_CAPACITY
    features = np.zeros((capacity, DESCRIPTOR_SIZE), dtype=np.float32)
    refs = np.full((capacity, 2), -1, dtype=np.int16)
    keys = np.full((capacity, ACTION_KEY_SIZE), -1, dtype=np.int32)
    mask = np.zeros(capacity, dtype=np.int8)
    features[:count] = decision.descriptors
    refs[:count] = decision.references
    keys[:count] = decision.key_array
    mask[:count] = 1
    arrays.update(
        candidate_features=features,
        candidate_refs=refs,
        candidate_keys=keys,
        candidate_mask=mask,
    )
    return arrays


def mapped_legacy_observation(
    observation: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Zero-extend old attacker observations for exact actor-logit comparison."""
    if (
        observation["unit_features"].shape != (MAX_UNITS, UNIT_FEATURE_SIZE)
        or observation["city_features"].shape != (MAX_CITIES, CITY_FEATURE_SIZE)
        or observation["global_features"].shape != (GLOBAL_FEATURE_SIZE,)
    ):
        raise ValueError("legacy observation shape differs from the transfer contract")
    mapped = {key: value.copy() for key, value in observation.items()}
    for key, size in (
        ("unit_features", MATCH_UNIT_FEATURE_SIZE),
        ("city_features", MATCH_CITY_FEATURE_SIZE),
        ("global_features", MATCH_GLOBAL_FEATURE_SIZE),
    ):
        old = mapped[key]
        extended = np.zeros((*old.shape[:-1], size), dtype=old.dtype)
        extended[..., : old.shape[-1]] = old
        mapped[key] = extended
    mapped["opponent_objective_ref"] = np.asarray([-1], dtype=np.int16)
    return mapped
