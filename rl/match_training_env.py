"""Episode-level scenario, seat, initiative and opponent sampling for SP06."""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from engine.matches import opponent
from engine.types import Owner
from rl.match_env import MatchCivEnv
from rl.match_pool import OpponentPool
from rl.match_scenarios import (
    SUPPORTED_FAMILIES,
    GeneratorConfig,
    MatchCase,
    generate_case,
)
from rl.match_scripts import TRAINING_STYLES, ScriptedMatchOpponent


def validate_mixture(mixture: Mapping[str, float]) -> dict[str, float]:
    if not mixture or any(
        family not in SUPPORTED_FAMILIES
        or type(weight) not in (int, float)
        or not 0 < weight <= 1
        for family, weight in mixture.items()
    ):
        raise ValueError("mixture needs positive weights for known match families")
    total = sum(mixture.values())
    if not 0.999999 <= total <= 1.000001:
        raise ValueError("match family probabilities must sum to one")
    return {
        family: float(mixture[family])
        for family in SUPPORTED_FAMILIES
        if family in mixture
    }


class GeneratedMatchEnv(MatchCivEnv):
    """Samples complete matches at reset; the script remains fixed within one."""

    def __init__(
        self,
        config: GeneratorConfig,
        *,
        run_seed: int,
        worker_rank: int,
        mixture: Mapping[str, float],
        validation_fingerprints: frozenset[str],
        action_limit: int = 1000,
        opponent_pool: Path | None = None,
        attacker_probability: float = 0.5,
    ) -> None:
        if not 0.0 <= attacker_probability <= 1.0:
            raise ValueError("attacker probability must be between 0 and 1")
        self.attacker_probability = attacker_probability
        if (
            type(run_seed) is not int
            or run_seed < 0
            or type(worker_rank) is not int
            or worker_rank < 0
        ):
            raise ValueError("run seed and worker rank must be nonnegative integers")
        self.config = config
        self.run_seed = run_seed
        self.worker_rank = worker_rank
        self.mixture = validate_mixture(mixture)
        self.validation_fingerprints = validation_fingerprints
        self._sampler = random.Random((run_seed + 1) * 1_000_003 + worker_rank)
        self._episode_index = 0
        self.case: MatchCase | None = None
        self.script_style: str | None = None
        self.opponent_id: str | None = None
        self.opponent_kind: str | None = None
        self.pool = OpponentPool(opponent_pool) if opponent_pool is not None else None
        self._episode_reward_components: dict[str, float] = {}
        placeholder = generate_case(
            config,
            family=next(iter(self.mixture)),
            index=0,
            stream_seed=run_seed * 10_000 + worker_rank,
            split="training",
            excluded=validation_fingerprints,
        )
        super().__init__(placeholder.spec, action_limit=action_limit)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._episode_reward_components = {}
        if seed is not None:
            self._sampler = random.Random((self.run_seed + 1) * 1_000_003 + seed)
        family = self._sampler.choices(
            list(self.mixture), weights=list(self.mixture.values()), k=1
        )[0]
        index = self._episode_index
        self._episode_index += 1
        self.case = generate_case(
            self.config,
            family=family,
            index=index,
            stream_seed=self.run_seed * 10_000 + self.worker_rank,
            split="training",
            excluded=self.validation_fingerprints,
        )
        initiative = self._sampler.choice(tuple(Owner))
        self.scenario = replace(self.case.spec, initiative=initiative)
        if self.attacker_probability == 0.5:
            self.learner_owner = self._sampler.choice(tuple(Owner))
        else:
            self.learner_owner = (
                Owner.ATTACKER
                if self._sampler.random() < self.attacker_probability
                else Owner.DEFENDER
            )
        self.opponent_owner = opponent(self.learner_owner)
        if self.pool is None:
            style = self._sampler.choice(TRAINING_STYLES)
            self.script_style = style.value
            self.opponent_id = f"script:{style.value}"
            self.opponent_kind = "script"
            self.opponent_factory = lambda engine_seed: ScriptedMatchOpponent(
                engine_seed, style
            )
        else:
            opponent_seed = self._sampler.randrange(2**31)
            self.opponent_id, frozen = self.pool.sample(self._sampler, opponent_seed)
            self.opponent_kind = (
                "script" if self.opponent_id.startswith("script:") else "policy"
            )
            self.script_style = (
                self.opponent_id.removeprefix("script:")
                if self.opponent_kind == "script"
                else ""
            )
            self.opponent_factory = lambda engine_seed: frozen
        observation, info = super().reset(seed=seed, options=options)
        return observation, {
            **info,
            "case_id": self.case.case_id,
            "family": family,
            "terrain_profile": self.case.terrain_profile,
            "fingerprint": self.case.fingerprint,
            "script_style": self.script_style,
            "opponent_id": self.opponent_id,
            "opponent_kind": self.opponent_kind,
            "learner_owner": int(self.learner_owner),
            "initiative": int(initiative),
        }

    def step(self, action_index: int):
        observation, reward, terminated, truncated, info = super().step(action_index)
        for name, value in info["reward_components"].items():
            self._episode_reward_components[name] = (
                self._episode_reward_components.get(name, 0.0) + value
            )
        if terminated or truncated:
            info["episode_reward_components"] = dict(self._episode_reward_components)
        info.update(
            case_id=self.case.case_id,
            family=self.case.family,
            terrain_profile=self.case.terrain_profile,
            fingerprint=self.case.fingerprint,
            script_style=self.script_style,
            opponent_id=self.opponent_id,
            opponent_kind=self.opponent_kind,
            learner_owner=int(self.learner_owner),
            initiative=int(self.scenario.initiative),
        )
        return observation, reward, terminated, truncated, info
