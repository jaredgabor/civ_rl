"""D07 split-safe defended/plain episode selection for the entity policy."""

from __future__ import annotations

import numpy as np

from engine.scenarios import InitialSiegeScenario
from rl.config import validate_seed
from rl.defended_suite import MIXTURE, DefendedCase, DefendedSuite
from rl.entity_env import EntityCivSiegeEnv
from rl.environment_spec import EA08Suite


class DefendedMixtureEnv(EntityCivSiegeEnv):
    """Sample train cases at 75/20/5; fixed validation/test need explicit IDs.

    This composes the existing canonical entity environment. D08 can pass it
    directly to PPO without altering the established EA08 environment modes.
    """

    def __init__(
        self,
        defended_suite: DefendedSuite,
        ea08_suite: EA08Suite,
        *,
        split: str = "train",
        **kwargs,
    ) -> None:
        if split not in ("train", "validation", "test"):
            raise ValueError("unknown D07 split")
        if not defended_suite.for_split(split) or not ea08_suite.for_split(split):
            raise ValueError("D07 requires both defended and EA08 cases")
        if any(
            key in kwargs
            for key in ("scenario", "environment", "ea08_suite", "defender_policy")
        ):
            raise ValueError("D07 owns the scenario, environment, and defender policy")
        self.defended_suite = defended_suite
        self.d07_ea08_suite = ea08_suite
        self.split = split
        self._d07_rng: np.random.Generator | None = None
        self._d07_family = "canonical"
        self._d07_id = "canonical"
        self._d07_case: DefendedCase | None = None
        super().__init__(scenario=InitialSiegeScenario(), **kwargs)

    def _select(self, options: dict | None) -> tuple[str, str, object, int | None]:
        if self.split == "train":
            if options is not None:
                raise ValueError("D07 training pool cannot select a fixed case")
            assert self._d07_rng is not None
            draw = self._d07_rng.random()
            family = (
                "defended"
                if draw < MIXTURE["defended"]
                else "ea08"
                if draw < MIXTURE["defended"] + MIXTURE["ea08"]
                else "canonical"
            )
            if family == "defended":
                pool = self.defended_suite.for_split("train")
                case = pool[int(self._d07_rng.integers(len(pool)))]
                return family, case.case_id, case, case.policy_seed
            if family == "ea08":
                pool = self.d07_ea08_suite.for_split("train")
                case = pool[int(self._d07_rng.integers(len(pool)))]
                return (
                    family,
                    case.scenario_id,
                    case,
                    int(self._d07_rng.integers(2**32)),
                )
            return "canonical", "canonical", None, int(self._d07_rng.integers(2**32))
        if type(options) is not dict or set(options) != {"family", "case_id"}:
            raise ValueError("D07 fixed reset requires family and case_id")
        family, case_id = options["family"], options["case_id"]
        if family == "defended":
            case = self.defended_suite.find(case_id, self.split)
            return family, case_id, case, case.policy_seed
        if family == "ea08":
            case = self.d07_ea08_suite.find(case_id, self.split)
            return family, case_id, case, None
        if family == "canonical" and case_id == "canonical":
            return family, case_id, None, None
        raise ValueError("unknown D07 fixed case")

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            validate_seed(seed)
        if self._d07_rng is None or seed is not None:
            self._d07_rng = np.random.default_rng(seed)
        family, case_id, case, engine_seed = self._select(options)
        if engine_seed is None:
            assert self._d07_rng is not None
            engine_seed = int(self._d07_rng.integers(2**32))
        previous = (
            self._scenario,
            self._defender_policy,
            self._d07_family,
            self._d07_id,
            self._d07_case,
        )
        self._d07_family, self._d07_id = family, case_id
        self._d07_case = case if isinstance(case, DefendedCase) else None
        self._defender_policy = (
            None if self._d07_case is None else self._d07_case.policy
        )
        self._scenario = (
            InitialSiegeScenario()
            if case is None
            else case.spec
            if self._d07_case
            else case.scenario()
        )
        try:
            return super().reset(seed=engine_seed)
        except BaseException:
            (
                self._scenario,
                self._defender_policy,
                self._d07_family,
                self._d07_id,
                self._d07_case,
            ) = previous
            raise

    def _episode_identity(self) -> str:
        return f"d07-{self._episode_serial}:{self._d07_family}:{self._d07_id}:engine-seed-{self.game.seed}"

    def _info(self, **kwargs) -> dict:
        info = super()._info(**kwargs)
        info.update(
            scenario_family=f"d07-{self._d07_family}",
            layout_id=self._d07_id,
            suite_digest=self.defended_suite.digest
            if self._d07_family == "defended"
            else self.d07_ea08_suite.digest
            if self._d07_family == "ea08"
            else None,
            split=self.split,
            roster_size=len(self.game.scenario.units) - int(self._d07_case is not None),
            d07_defender_kind=None
            if self._d07_case is None
            else self._d07_case.defender_kind.name.lower(),
            d07_defender_policy=None
            if self._d07_case is None
            else self._d07_case.policy.value,
        )
        return info
