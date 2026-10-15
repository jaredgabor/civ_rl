"""Reference policies and CPU randomness isolation; no Civ-RL training here."""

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
from rl.config import AgentConfig, contract_versions, validate_seed
from rl.env import CivSiegeEnv
from rl.environment_spec import EnvironmentSpec


@contextmanager
def preserve_random_state():
    """Restore all CPU RNGs touched by SB3 initialization and evaluation."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state().clone()
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)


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
        observation: np.ndarray,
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
        return encode_action(INITIAL_VICTORY_TRACE.actions[step])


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

    def __init__(self, *, seed: int = 0, config: AgentConfig = AgentConfig()) -> None:
        validate_seed(seed)
        self.label = f"untrained-seed-{seed}"
        self.config = config
        with preserve_random_state(), cpu_threads(config.torch_threads):
            env = CivSiegeEnv(config=config)
            try:
                self.model = MaskablePPO(
                    "MlpPolicy",
                    env,
                    device="cpu",
                    seed=seed,
                    learning_rate=config.learning_rate,
                    n_steps=config.n_steps,
                    batch_size=config.batch_size,
                    n_epochs=config.n_epochs,
                    gamma=config.gamma,
                    gae_lambda=config.gae_lambda,
                    clip_range=config.clip_range,
                    ent_coef=config.ent_coef,
                    vf_coef=config.vf_coef,
                    max_grad_norm=config.max_grad_norm,
                    policy_kwargs={
                        "net_arch": {
                            "pi": list(config.hidden_sizes),
                            "vf": list(config.hidden_sizes),
                        }
                    },
                )
            finally:
                env.close()

    def choose(self, observation, mask, *, step, deterministic, rng) -> int:
        action, _ = self.model.predict(
            observation,
            action_masks=mask,
            deterministic=deterministic,
        )
        return normalize_action_id(np.asarray(action).item())


class ModelPolicy:
    """A masked trained or in-memory policy with a stable evaluation label."""

    def __init__(
        self,
        model: MaskablePPO,
        *,
        label: str,
        config: AgentConfig,
        environment: EnvironmentSpec = EnvironmentSpec(),
    ):
        self.model, self.label, self.config = model, label, config
        self.environment = environment

    @classmethod
    def load(cls, checkpoint: str | Path) -> "ModelPolicy":
        checkpoint = Path(checkpoint)
        manifest = json.loads((checkpoint.parent.parent / "manifest.json").read_text())
        contracts = manifest.get("contract_versions")
        if (
            type(contracts) is not dict
            or contracts.get("observation") not in (2, 3)
            or any(
                contracts.get(name) != value
                for name, value in (("config", 2), ("action", 1), ("reward", 2))
            )
        ):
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
        expected_contracts = contract_versions(
            observation_version=environment.observation_version
        )
        if manifest["contract_versions"] != expected_contracts:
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
        probe = CivSiegeEnv(config=config, environment=probe_environment)
        try:
            if (
                model.observation_space != probe.observation_space
                or model.action_space != probe.action_space
            ):
                raise ValueError("checkpoint observation/action spaces do not match")
        finally:
            probe.close()
        return cls(
            model,
            label=f"checkpoint-seed-{manifest['seed']}",
            config=config,
            environment=environment,
        )

    def choose(self, observation, mask, *, step, deterministic, rng) -> int:
        action, _ = self.model.predict(
            observation, action_masks=mask, deterministic=deterministic
        )
        return normalize_action_id(np.asarray(action).item())
