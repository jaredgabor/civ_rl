"""Reference policies and CPU randomness isolation; no Civ-RL training here."""

import hashlib
import json
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from engine.traces import INITIAL_VICTORY_TRACE
from rl.actions import encode_action, normalize_action_id
from rl.candidates import DEFAULT_CANDIDATE_CAPACITY, action_key
from rl.config import (
    AgentConfig,
    contract_versions,
    contracts_compatible_for_entity_upgrade,
    validate_seed,
)
from rl.environment_spec import EnvironmentSpec
from rl.model import (
    LEGACY_MLP,
    is_candidate_model_family,
    make_environment,
    make_model,
    model_contract_versions,
    model_identity_from_manifest,
    model_metadata,
)

Observation = np.ndarray | dict[str, np.ndarray]


@contextmanager
def preserve_random_state(*, include_mps: bool = False):
    """Restore RNGs touched by SB3 initialization and evaluation."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state().clone()
    mps_state = torch.mps.get_rng_state().clone() if include_mps else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if mps_state is not None:
            torch.mps.set_rng_state(mps_state)


def policy_uses_mps(policy: object) -> bool:
    device = getattr(getattr(policy, "model", None), "device", None)
    return getattr(device, "type", None) == "mps"


@contextmanager
def cpu_threads(count: int):
    previous = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def seed_sampling(seed: int) -> None:
    validate_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Policy(Protocol):
    label: str

    def choose(
        self,
        observation: Observation,
        mask: np.ndarray,
        *,
        step: int,
        deterministic: bool,
        rng: np.random.Generator,
    ) -> int: ...


class ScriptedPolicy:
    label = "scripted"

    def choose(self, observation, mask, *, step, deterministic, rng) -> int:
        if step >= len(INITIAL_VICTORY_TRACE.actions):
            raise RuntimeError("winning script exhausted without capture")
        action = INITIAL_VICTORY_TRACE.actions[step]
        if isinstance(observation, dict):
            key = np.asarray(action_key(action), dtype=np.int32)
            rows = np.flatnonzero(
                np.all(observation["candidate_keys"] == key, axis=1) & mask
            )
            if len(rows) != 1:
                raise RuntimeError("scripted action is absent from candidate list")
            return int(rows[0])
        return encode_action(action)


class RandomLegalPolicy:
    label = "random-legal"

    def choose(self, observation, mask, *, step, deterministic, rng) -> int:
        if deterministic:
            raise ValueError("random-legal baseline requires stochastic evaluation")
        legal = np.flatnonzero(mask)
        if not len(legal):
            raise RuntimeError("no legal action in a live episode")
        return int(rng.choice(legal))


class UntrainedPolicy:
    """Fresh MaskablePPO network; evaluation never calls learn()."""

    def __init__(
        self,
        *,
        seed: int = 0,
        config: AgentConfig = AgentConfig(),
        model_family: str = LEGACY_MLP,
        candidate_capacity: int = DEFAULT_CANDIDATE_CAPACITY,
    ) -> None:
        validate_seed(seed)
        self.label = (
            f"untrained-seed-{seed}"
            if model_family == LEGACY_MLP
            else f"untrained-{model_family}-seed-{seed}"
        )
        self.config = config
        self.model_family = model_family
        self.candidate_capacity = candidate_capacity
        self.checkpoint_identity = None
        with preserve_random_state(), cpu_threads(config.torch_threads):
            env = make_environment(
                model_family,
                config=config,
                candidate_capacity=candidate_capacity,
            )
            try:
                self.model = make_model(
                    model_family,
                    env,
                    config=config,
                    seed=seed,
                    candidate_capacity=candidate_capacity,
                )
            finally:
                env.close()

    def choose(self, observation, mask, *, step, deterministic, rng) -> int:
        action, _ = self.model.predict(
            observation,
            action_masks=mask,
            deterministic=deterministic,
        )
        value = np.asarray(action).item()
        return (
            int(value)
            if is_candidate_model_family(self.model_family)
            else normalize_action_id(value)
        )


class ModelPolicy:
    """A masked trained or in-memory policy with a stable evaluation label."""

    def __init__(
        self,
        model: MaskablePPO,
        *,
        label: str,
        config: AgentConfig,
        environment: EnvironmentSpec = EnvironmentSpec(),
        model_family: str = LEGACY_MLP,
        candidate_capacity: int = DEFAULT_CANDIDATE_CAPACITY,
        checkpoint_identity: str | None = None,
    ):
        self.model, self.label, self.config = model, label, config
        self.environment = environment
        self.model_family = model_family
        self.candidate_capacity = candidate_capacity
        self.checkpoint_identity = checkpoint_identity

    @classmethod
    def load(cls, checkpoint: str | Path) -> "ModelPolicy":
        checkpoint = Path(checkpoint)
        manifest = json.loads((checkpoint.parent.parent / "manifest.json").read_text())
        model_family, candidate_capacity = model_identity_from_manifest(manifest)
        contracts = manifest.get("contract_versions")
        if type(contracts) is not dict:
            raise ValueError("checkpoint contract versions are unsupported")
        try:
            initial_expected = (
                model_contract_versions(model_family)
                if is_candidate_model_family(model_family)
                else contract_versions(observation_version=contracts["observation"])
            )
        except (KeyError, ValueError) as exc:
            raise ValueError("checkpoint contract versions are unsupported") from exc
        if not contracts_compatible_for_entity_upgrade(contracts, initial_expected):
            raise ValueError("checkpoint contract versions are unsupported")
        if "environment_spec" in manifest:
            environment = EnvironmentSpec.from_dict(manifest["environment_spec"])
        elif manifest.get("version") == 1:
            environment = EnvironmentSpec.from_dict(
                {
                    "version": 1,
                    "mode": "canonical",
                    "family": None,
                    "suite_digest": None,
                    "split": None,
                    "canonical_probability": 0.0,
                }
            )
        else:
            raise ValueError("checkpoint manifest lacks environment specification")
        expected_contracts = model_contract_versions(
            model_family, observation_version=environment.observation_version
        )
        if not contracts_compatible_for_entity_upgrade(
            manifest["contract_versions"], expected_contracts
        ):
            raise ValueError(
                "checkpoint contract versions do not match its environment"
            )
        config = AgentConfig.from_dict(manifest["config"])
        model = MaskablePPO.load(checkpoint, device="cpu")
        probe_environment = (
            EnvironmentSpec.from_dict(
                {
                    "version": 1,
                    "mode": "canonical",
                    "family": None,
                    "suite_digest": None,
                    "split": None,
                    "canonical_probability": 0.0,
                }
            )
            if environment.observation_version == 2
            else EnvironmentSpec()
        )
        probe = make_environment(
            model_family,
            config=config,
            environment=probe_environment,
            candidate_capacity=candidate_capacity,
        )
        try:
            if (
                model.observation_space != probe.observation_space
                or model.action_space != probe.action_space
            ):
                raise ValueError("checkpoint observation/action spaces do not match")
            metadata = manifest.get("model")
            if metadata is not None:
                actual = model_metadata(
                    model_family,
                    candidate_capacity=candidate_capacity,
                    model=model,
                    hidden_sizes=config.hidden_sizes,
                )
                if metadata.get("parameter_count") != actual["parameter_count"]:
                    raise ValueError("checkpoint parameter count differs from manifest")
        finally:
            probe.close()
        return cls(
            model,
            label=f"checkpoint-seed-{manifest['seed']}",
            config=config,
            environment=environment,
            model_family=model_family,
            candidate_capacity=candidate_capacity,
            checkpoint_identity=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        )

    def choose(self, observation, mask, *, step, deterministic, rng) -> int:
        action, _ = self.model.predict(
            observation, action_masks=mask, deterministic=deterministic
        )
        value = np.asarray(action).item()
        return (
            int(value)
            if is_candidate_model_family(self.model_family)
            else normalize_action_id(value)
        )
