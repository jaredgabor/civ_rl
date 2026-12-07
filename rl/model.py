"""Versioned model-family factories and persistence metadata."""

from __future__ import annotations

from typing import Any

from sb3_contrib import MaskablePPO

from rl.candidate_env import CandidateCivSiegeEnv, candidate_contract_versions
from rl.candidate_network import (
    ACTION_HIDDEN_SIZE,
    EXPECTED_PARAMETER_COUNT,
    SCORER_HIDDEN_SIZE,
    STATE_HIDDEN_SIZE,
)
from rl.candidate_policy import CandidateActorCriticPolicy
from rl.candidates import (
    ACTION_KEY_SIZE,
    DEFAULT_CANDIDATE_CAPACITY,
    DESCRIPTOR_SIZE,
)
from rl.config import AgentConfig, contract_versions
from rl.entity_env import EntityCivSiegeEnv, entity_contract_versions
from rl.entity_network import (
    ACTION_WIDTH,
    ATTENTION_HEADS,
    EXPECTED_ENTITY_PARAMETER_COUNT,
    FEED_FORWARD_WIDTH,
    MODEL_WIDTH,
)
from rl.entity_observation import (
    MAX_CITIES,
    MAX_TILES,
    MAX_UNITS,
    TOKEN_CAPACITY,
)
from rl.entity_policy import EntityAttentionActorCriticPolicy
from rl.env import CivSiegeEnv
from rl.environment_spec import EA08Suite, EnvironmentSpec, PlacementSuite, TerrainSuite
from rl.observation import OBSERVATION_V3_SIZE

LEGACY_MLP = "legacy_mlp"
CANDIDATE_SCORER = "candidate_scorer"
ENTITY_ATTENTION_SCORER = "entity_attention_scorer"
MODEL_FAMILIES = (LEGACY_MLP, CANDIDATE_SCORER, ENTITY_ATTENTION_SCORER)
MODEL_VERSION = 1


def validate_model_family(model_family: str) -> str:
    if model_family not in MODEL_FAMILIES:
        raise ValueError(f"model family must be one of {MODEL_FAMILIES}")
    return model_family


def is_candidate_model_family(model_family: str) -> bool:
    return model_family in (CANDIDATE_SCORER, ENTITY_ATTENTION_SCORER)


def model_contract_versions(
    model_family: str, *, observation_version: int = 3
) -> dict[str, int]:
    validate_model_family(model_family)
    if model_family == ENTITY_ATTENTION_SCORER:
        if observation_version != 3:
            raise ValueError(
                "entity attention scorer requires environment observation v3"
            )
        return entity_contract_versions()
    if model_family == CANDIDATE_SCORER:
        if observation_version != 3:
            raise ValueError("candidate scorer requires state observation v3")
        return candidate_contract_versions()
    return contract_versions(observation_version=observation_version)


def make_environment(
    model_family: str,
    *,
    config: AgentConfig = AgentConfig(),
    environment: EnvironmentSpec = EnvironmentSpec(),
    suite: PlacementSuite | None = None,
    terrain_suite: TerrainSuite | None = None,
    ea08_suite: EA08Suite | None = None,
    candidate_capacity: int = DEFAULT_CANDIDATE_CAPACITY,
):
    validate_model_family(model_family)
    kwargs = {
        "config": config,
        "environment": environment,
        "suite": suite,
        "terrain_suite": terrain_suite,
        "ea08_suite": ea08_suite,
    }
    if model_family == ENTITY_ATTENTION_SCORER:
        return EntityCivSiegeEnv(**kwargs, candidate_capacity=candidate_capacity)
    if model_family == CANDIDATE_SCORER:
        return CandidateCivSiegeEnv(**kwargs, candidate_capacity=candidate_capacity)
    return CivSiegeEnv(**kwargs)


def make_model(
    model_family: str,
    env,
    *,
    config: AgentConfig,
    seed: int,
    candidate_capacity: int = DEFAULT_CANDIDATE_CAPACITY,
    device: str = "cpu",
) -> MaskablePPO:
    validate_model_family(model_family)
    common: dict[str, Any] = {
        "device": device,
        "seed": seed,
        "learning_rate": config.learning_rate,
        "n_steps": config.n_steps,
        "batch_size": config.batch_size,
        "n_epochs": config.n_epochs,
        "gamma": config.gamma,
        "gae_lambda": config.gae_lambda,
        "clip_range": config.clip_range,
        "ent_coef": config.ent_coef,
        "vf_coef": config.vf_coef,
        "max_grad_norm": config.max_grad_norm,
    }
    if model_family == ENTITY_ATTENTION_SCORER:
        return MaskablePPO(
            EntityAttentionActorCriticPolicy,
            env,
            policy_kwargs={"candidate_capacity": candidate_capacity},
            **common,
        )
    if model_family == CANDIDATE_SCORER:
        return MaskablePPO(
            CandidateActorCriticPolicy,
            env,
            policy_kwargs={"candidate_capacity": candidate_capacity},
            **common,
        )
    return MaskablePPO(
        "MlpPolicy",
        env,
        policy_kwargs={
            "net_arch": {
                "pi": list(config.hidden_sizes),
                "vf": list(config.hidden_sizes),
            }
        },
        **common,
    )


def parameter_count(model: MaskablePPO) -> int:
    return sum(parameter.numel() for parameter in model.policy.parameters())


def model_metadata(
    model_family: str,
    *,
    candidate_capacity: int = DEFAULT_CANDIDATE_CAPACITY,
    model: MaskablePPO | None = None,
    hidden_sizes: tuple[int, ...] = (64, 64),
) -> dict[str, Any]:
    validate_model_family(model_family)
    count = None if model is None else parameter_count(model)
    if model_family == ENTITY_ATTENTION_SCORER:
        if candidate_capacity != DEFAULT_CANDIDATE_CAPACITY:
            raise ValueError("entity attention scorer requires candidate capacity 256")
        if count is not None and count != EXPECTED_ENTITY_PARAMETER_COUNT:
            raise ValueError("entity attention parameter count differs from v1")
        return {
            "family": model_family,
            "version": MODEL_VERSION,
            "parameter_count": count or EXPECTED_ENTITY_PARAMETER_COUNT,
            "candidate_capacity": candidate_capacity,
            "descriptor_size": DESCRIPTOR_SIZE,
            "action_key_size": ACTION_KEY_SIZE,
            "tile_capacity": MAX_TILES,
            "unit_capacity": MAX_UNITS,
            "city_capacity": MAX_CITIES,
            "token_capacity": TOKEN_CAPACITY,
            "model_width": MODEL_WIDTH,
            "action_width": ACTION_WIDTH,
            "feed_forward_width": FEED_FORWARD_WIDTH,
            "attention_heads": ATTENTION_HEADS,
        }
    if model_family == CANDIDATE_SCORER:
        if type(candidate_capacity) is not int or candidate_capacity <= 0:
            raise ValueError("candidate capacity must be a positive integer")
        if count is not None and count != EXPECTED_PARAMETER_COUNT:
            raise ValueError("candidate scorer parameter count differs from v1")
        return {
            "family": model_family,
            "version": MODEL_VERSION,
            "parameter_count": count or EXPECTED_PARAMETER_COUNT,
            "candidate_capacity": candidate_capacity,
            "state_size": OBSERVATION_V3_SIZE,
            "descriptor_size": DESCRIPTOR_SIZE,
            "action_key_size": ACTION_KEY_SIZE,
            "state_hidden_size": STATE_HIDDEN_SIZE,
            "action_hidden_size": ACTION_HIDDEN_SIZE,
            "scorer_hidden_size": SCORER_HIDDEN_SIZE,
        }
    return {
        "family": model_family,
        "version": MODEL_VERSION,
        "parameter_count": count,
        "candidate_capacity": None,
        "hidden_sizes": list(hidden_sizes),
    }


def model_identity_from_manifest(manifest: dict) -> tuple[str, int]:
    """Read new metadata while treating historical manifests as legacy-only."""
    metadata = manifest.get("model")
    if metadata is None:
        return LEGACY_MLP, DEFAULT_CANDIDATE_CAPACITY
    if type(metadata) is not dict or metadata.get("version") != MODEL_VERSION:
        raise ValueError("checkpoint model metadata is unsupported")
    family = validate_model_family(metadata.get("family"))
    capacity = metadata.get("candidate_capacity")
    if is_candidate_model_family(family):
        expected = model_metadata(family, candidate_capacity=capacity)
        if metadata != expected:
            raise ValueError("checkpoint candidate model metadata is incompatible")
        return family, capacity
    if capacity is not None:
        raise ValueError("legacy model cannot declare candidate capacity")
    return family, DEFAULT_CANDIDATE_CAPACITY
