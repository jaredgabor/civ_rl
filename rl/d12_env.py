"""D12 training mixture: 80% frozen D08 pool and 20% tactical drills."""

from __future__ import annotations

import numpy as np

from engine.types import Owner
from rl.config import validate_seed
from rl.defended_env import DefendedMixtureEnv
from rl.entity_env import EntityCivSiegeEnv
from rl.tactical_scenarios import TacticalCase, TacticalSuite

D12_MIXTURE = {"d08": 0.80, "tactical": 0.20}
EXPANDED_TACTICAL_MIXTURE = {"d08": 0.50, "tactical": 0.50}


class D12MixtureEnv(DefendedMixtureEnv):
    """Sample only training cases; D08's conditional 75/20/5 stays intact."""

    def __init__(
        self,
        defended_suite,
        ea08_suite,
        tactical_suite: TacticalSuite,
        tactical_probability: float = D12_MIXTURE["tactical"],
        **kwargs,
    ) -> None:
        if not tactical_suite.for_split("train") or not tactical_suite.for_split(
            "validation"
        ):
            raise ValueError(
                "D12 requires distinct tactical train and validation cases"
            )
        if not 0 < tactical_probability < 1:
            raise ValueError("tactical probability must be between zero and one")
        self.tactical_suite = tactical_suite
        self.tactical_probability = tactical_probability
        self._d12_rng: np.random.Generator | None = None
        self._d12_case: TacticalCase | None = None
        super().__init__(defended_suite, ea08_suite, split="train", **kwargs)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if options is not None:
            raise ValueError("D12 training cannot select fixed validation cases")
        if seed is not None:
            validate_seed(seed)
        if self._d12_rng is None or seed is not None:
            streams = np.random.SeedSequence(seed).spawn(2)
            self._d12_rng = np.random.default_rng(streams[0])
            self._d07_rng = np.random.default_rng(streams[1])
        assert self._d12_rng is not None
        if self._d12_rng.random() >= self.tactical_probability:
            self._d12_case = None
            return super().reset()
        pool = self.tactical_suite.for_split("train")
        case = pool[int(self._d12_rng.integers(len(pool)))]
        previous = (
            self._scenario,
            self._defender_policy,
            self._d07_family,
            self._d07_id,
            self._d07_case,
            self._d12_case,
        )
        self._d12_case = case
        self._scenario = case.spec
        self._defender_policy = case.defender_policy
        self._d07_family = "tactical"
        self._d07_id = case.case_id
        self._d07_case = None
        try:
            return EntityCivSiegeEnv.reset(self, seed=case.engine_seed)
        except BaseException:
            (
                self._scenario,
                self._defender_policy,
                self._d07_family,
                self._d07_id,
                self._d07_case,
                self._d12_case,
            ) = previous
            raise

    def _episode_identity(self) -> str:
        return f"d12-{self._episode_serial}:{self._d07_family}:{self._d07_id}:engine-seed-{self.game.seed}"

    def _info(self, **kwargs) -> dict:
        info = super()._info(**kwargs)
        info["d12_source"] = "tactical" if self._d12_case else "d08"
        if self._d12_case is not None:
            info.update(
                scenario_family="d12-tactical",
                suite_digest=self.tactical_suite.digest,
                roster_size=sum(
                    unit.owner == Owner.ATTACKER for unit in self.game.scenario.units
                ),
                tactical_case_id=self._d12_case.case_id,
                tactical_tactic=self._d12_case.tactic,
            )
        return info
