"""Versioned scenario-source selection, separate from PPO settings."""

from dataclasses import asdict, dataclass, fields
from pathlib import Path

from rl.config import LEGACY_OBSERVATION_VERSION, OBSERVATION_VERSION
from rl.ea08_scenario_suite import (
    FAMILY as EA08_FAMILY,
)
from rl.ea08_scenario_suite import (
    EA08Scenario,
)
from rl.ea08_scenario_suite import (
    load_suite as load_ea08_suite,
)
from rl.placement_suite import load_suite as load_placement_suite
from rl.placements import FAMILY as PLACEMENT_FAMILY
from rl.placements import SPLITS, Placement
from rl.terrain_layouts import FAMILY as TERRAIN_FAMILY
from rl.terrain_layouts import PROFILES, TerrainLayout
from rl.terrain_suite import load_suite as load_terrain_suite

ENVIRONMENT_SPEC_VERSION = 2
LEGACY_ENVIRONMENT_SPEC_VERSION = 1
ACCEPTED_SUITE_DIGEST = (
    "7202ad769defe1cec856b88df3ae6d365f40082000351253521dbf0ecc71f098"
)
MM06C_FINAL_PLACEMENT_SUITE_DIGEST = (
    "704a8e1b698e8d3091ac67b27a7270fa220b36797d0f64d35cdf6f43cd9f49a6"
)
ACCEPTED_TERRAIN_SUITE_DIGEST = (
    "96e27dd1e4867ef2c1002da4207bac51395da80959ccb0f1044e003c6013a271"
)
MM06_COMPARISON_TERRAIN_SUITE_DIGEST = (
    "fd3962dae2a9f43fb9d68243ee07b721c6141a0c941c247436340fbc78456c75"
)
ACCEPTED_EA08_SUITE_DIGEST = (
    "6093159b81f82fcd8a548ac163c6c9b893aa5064e2b1cdabc545a3f824c0ed28"
)
CORE_TERRAIN_PROFILES = ("hills", "mountains", "rivers")
assert set(CORE_TERRAIN_PROFILES) < set(PROFILES)


@dataclass(frozen=True, slots=True)
class EnvironmentSpec:
    version: int = ENVIRONMENT_SPEC_VERSION
    mode: str = "canonical"
    family: str | None = None
    suite_digest: str | None = None
    split: str | None = None
    canonical_probability: float = 0.0
    observation_version: int = OBSERVATION_VERSION
    placement_suite_digest: str | None = None
    placement_probability: float = 0.0
    terrain_probability: float = 0.0

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version not in (
            LEGACY_ENVIRONMENT_SPEC_VERSION,
            ENVIRONMENT_SPEC_VERSION,
        ):
            raise ValueError("unsupported environment specification version")
        if self.observation_version not in (
            LEGACY_OBSERVATION_VERSION,
            OBSERVATION_VERSION,
        ):
            raise ValueError("unsupported observation version")
        if self.version == LEGACY_ENVIRONMENT_SPEC_VERSION:
            if (
                self.observation_version != LEGACY_OBSERVATION_VERSION
                or self.placement_suite_digest is not None
                or self.placement_probability != 0.0
                or self.terrain_probability != 0.0
            ):
                raise ValueError("legacy environments require the v1/v2 contracts")
            self._validate_open_mode()
            return
        if self.observation_version != OBSERVATION_VERSION:
            raise ValueError("new environment specifications require observation v3")
        if self.mode in ("canonical", "fixed", "train_pool"):
            if self.placement_suite_digest is not None or any(
                (self.placement_probability, self.terrain_probability)
            ):
                raise ValueError("open modes cannot also select terrain sources")
            self._validate_open_mode()
        elif self.mode in ("ea08_fixed", "ea08_train_pool"):
            if (
                self.family != EA08_FAMILY
                or self.suite_digest != ACCEPTED_EA08_SUITE_DIGEST
                or self.placement_suite_digest is not None
                or any((self.placement_probability, self.terrain_probability))
            ):
                raise ValueError("EA08 mode requires the frozen scenario suite")
            if self.mode == "ea08_fixed":
                if (
                    self.split not in ("validation", "test")
                    or self.canonical_probability
                ):
                    raise ValueError("fixed EA08 mode requires validation/test only")
            elif self.split != "train" or self.canonical_probability != 0.25:
                raise ValueError("EA08 training requires 25% canonical rehearsal")
        elif self.mode in (
            "terrain_fixed",
            "terrain_train_pool",
            "terrain_mountain_train_pool",
            "terrain_core_train_pool",
        ):
            if (
                self.family != TERRAIN_FAMILY
                or self.placement_suite_digest != ACCEPTED_SUITE_DIGEST
            ):
                raise ValueError("terrain mode requires frozen suite digests")
            if self.mode == "terrain_fixed":
                if (
                    self.suite_digest
                    not in (
                        ACCEPTED_TERRAIN_SUITE_DIGEST,
                        MM06_COMPARISON_TERRAIN_SUITE_DIGEST,
                    )
                    or self.split not in SPLITS
                    or any(
                        (
                            self.canonical_probability,
                            self.placement_probability,
                            self.terrain_probability,
                        )
                    )
                ):
                    raise ValueError(
                        "fixed terrain mode requires one split and no mixture"
                    )
            elif self.mode in ("terrain_train_pool", "terrain_core_train_pool"):
                if (
                    self.suite_digest != ACCEPTED_TERRAIN_SUITE_DIGEST
                    or self.split != "train"
                    or self.canonical_probability != 0.05
                    or self.placement_probability != 0.20
                    or self.terrain_probability != 0.75
                ):
                    raise ValueError("terrain pool requires the frozen 75/20/5 mixture")
            elif (
                self.suite_digest != ACCEPTED_TERRAIN_SUITE_DIGEST
                or self.split != "train"
                or self.canonical_probability != 0.0
                or self.placement_probability != 0.0
                or self.terrain_probability != 1.0
            ):
                raise ValueError(
                    "mountain pool requires the frozen mountain-only mixture"
                )
        else:
            raise ValueError("unknown environment mode")

    def _validate_open_mode(self) -> None:
        if self.mode == "canonical":
            if (
                self.family,
                self.suite_digest,
                self.split,
                self.canonical_probability,
            ) != (None, None, None, 0.0):
                raise ValueError("canonical mode cannot select a suite")
        elif self.mode in ("fixed", "train_pool"):
            if self.family != PLACEMENT_FAMILY or self.suite_digest not in (
                ACCEPTED_SUITE_DIGEST,
                MM06C_FINAL_PLACEMENT_SUITE_DIGEST,
            ):
                raise ValueError("placement mode requires a frozen family and digest")
            if self.mode == "fixed":
                if self.split not in SPLITS or self.canonical_probability != 0.0:
                    raise ValueError(
                        "fixed mode requires one suite split and no mixture"
                    )
            elif (
                self.suite_digest != ACCEPTED_SUITE_DIGEST
                or self.split != "train"
                or self.canonical_probability != 0.1
            ):
                raise ValueError(
                    "open training pool requires train split and 10% canonical"
                )
        else:
            raise ValueError("legacy environment supports only open modes")

    @classmethod
    def fixed(
        cls, split: str, *, suite_digest: str = ACCEPTED_SUITE_DIGEST
    ) -> "EnvironmentSpec":
        return cls(
            mode="fixed",
            family=PLACEMENT_FAMILY,
            suite_digest=suite_digest,
            split=split,
        )

    @classmethod
    def train_pool(cls) -> "EnvironmentSpec":
        return cls(
            mode="train_pool",
            family=PLACEMENT_FAMILY,
            suite_digest=ACCEPTED_SUITE_DIGEST,
            split="train",
            canonical_probability=0.1,
        )

    @classmethod
    def terrain_fixed(
        cls,
        split: str,
        *,
        suite_digest: str = ACCEPTED_TERRAIN_SUITE_DIGEST,
    ) -> "EnvironmentSpec":
        return cls(
            mode="terrain_fixed",
            family=TERRAIN_FAMILY,
            suite_digest=suite_digest,
            placement_suite_digest=ACCEPTED_SUITE_DIGEST,
            split=split,
        )

    @classmethod
    def terrain_train_pool(cls) -> "EnvironmentSpec":
        return cls(
            mode="terrain_train_pool",
            family=TERRAIN_FAMILY,
            suite_digest=ACCEPTED_TERRAIN_SUITE_DIGEST,
            placement_suite_digest=ACCEPTED_SUITE_DIGEST,
            split="train",
            canonical_probability=0.05,
            placement_probability=0.20,
            terrain_probability=0.75,
        )

    @classmethod
    def mountain_train_pool(cls) -> "EnvironmentSpec":
        """Select only Step 2 mountain-profile training layouts."""
        return cls(
            mode="terrain_mountain_train_pool",
            family=TERRAIN_FAMILY,
            suite_digest=ACCEPTED_TERRAIN_SUITE_DIGEST,
            placement_suite_digest=ACCEPTED_SUITE_DIGEST,
            split="train",
            terrain_probability=1.0,
        )

    @classmethod
    def core_terrain_train_pool(cls) -> "EnvironmentSpec":
        """Select hills, mountains, and rivers with open-map rehearsal."""
        return cls(
            mode="terrain_core_train_pool",
            family=TERRAIN_FAMILY,
            suite_digest=ACCEPTED_TERRAIN_SUITE_DIGEST,
            placement_suite_digest=ACCEPTED_SUITE_DIGEST,
            split="train",
            canonical_probability=0.05,
            placement_probability=0.20,
            terrain_probability=0.75,
        )

    @classmethod
    def ea08_fixed(cls, split: str) -> "EnvironmentSpec":
        return cls(
            mode="ea08_fixed",
            family=EA08_FAMILY,
            suite_digest=ACCEPTED_EA08_SUITE_DIGEST,
            split=split,
        )

    @classmethod
    def ea08_train_pool(cls) -> "EnvironmentSpec":
        return cls(
            mode="ea08_train_pool",
            family=EA08_FAMILY,
            suite_digest=ACCEPTED_EA08_SUITE_DIGEST,
            split="train",
            canonical_probability=0.25,
        )

    def to_dict(self) -> dict:
        result = asdict(self)
        if self.version == LEGACY_ENVIRONMENT_SPEC_VERSION:
            return {
                key: result[key]
                for key in (
                    "version",
                    "mode",
                    "family",
                    "suite_digest",
                    "split",
                    "canonical_probability",
                )
            }
        return result

    @classmethod
    def from_dict(cls, value: object) -> "EnvironmentSpec":
        if type(value) is not dict:
            raise ValueError("environment specification must be an object")
        legacy_fields = {
            "version",
            "mode",
            "family",
            "suite_digest",
            "split",
            "canonical_probability",
        }
        if set(value) == legacy_fields and value.get("version") == 1:
            return cls(
                **value,
                observation_version=LEGACY_OBSERVATION_VERSION,
            )
        if set(value) != {item.name for item in fields(cls)}:
            raise ValueError("environment specification has missing or unknown fields")
        return cls(**value)


@dataclass(frozen=True, slots=True)
class PlacementSuite:
    path: Path
    digest: str
    layouts: tuple[Placement, ...]

    @classmethod
    def load(cls, path: str | Path) -> "PlacementSuite":
        path = Path(path).resolve()
        payload, layouts = load_placement_suite(path)
        if payload["digest"] not in (
            ACCEPTED_SUITE_DIGEST,
            MM06C_FINAL_PLACEMENT_SUITE_DIGEST,
        ):
            raise ValueError("suite file is not a frozen placement suite")
        return cls(path, payload["digest"], layouts)

    def for_split(self, split: str) -> tuple[Placement, ...]:
        if split not in SPLITS:
            raise ValueError("unknown placement split")
        return tuple(row for row in self.layouts if row.split == split)

    def find(self, layout_id: str, split: str) -> Placement:
        return _find(self.layouts, layout_id, split)


@dataclass(frozen=True, slots=True)
class TerrainSuite:
    path: Path
    placement_path: Path
    digest: str
    placement_digest: str
    layouts: tuple[TerrainLayout, ...]

    @classmethod
    def load(cls, path: str | Path, placement_suite_path: str | Path) -> "TerrainSuite":
        path = Path(path).resolve()
        placement_path = Path(placement_suite_path).resolve()
        payload, layouts, placement_payload, _ = load_terrain_suite(
            path, placement_path
        )
        if (
            payload["digest"]
            not in (
                ACCEPTED_TERRAIN_SUITE_DIGEST,
                MM06_COMPARISON_TERRAIN_SUITE_DIGEST,
            )
            or placement_payload["digest"] != ACCEPTED_SUITE_DIGEST
        ):
            raise ValueError("suite files are not a frozen terrain/placement pair")
        return cls(
            path,
            placement_path,
            payload["digest"],
            placement_payload["digest"],
            layouts,
        )

    def for_split(self, split: str) -> tuple[TerrainLayout, ...]:
        if split not in SPLITS:
            raise ValueError("unknown terrain split")
        return tuple(row for row in self.layouts if row.split == split)

    def for_profile(self, split: str, profile: str) -> tuple[TerrainLayout, ...]:
        if profile not in PROFILES:
            raise ValueError("unknown terrain profile")
        return tuple(row for row in self.for_split(split) if row.profile == profile)

    def find(self, layout_id: str, split: str) -> TerrainLayout:
        return _find(self.layouts, layout_id, split)


@dataclass(frozen=True, slots=True)
class EA08Suite:
    path: Path
    digest: str
    scenarios: tuple[EA08Scenario, ...]

    @classmethod
    def load(cls, path: str | Path) -> "EA08Suite":
        path = Path(path).resolve()
        payload, scenarios = load_ea08_suite(path)
        if payload["digest"] != ACCEPTED_EA08_SUITE_DIGEST:
            raise ValueError("suite file is not the frozen EA08 scenario suite")
        return cls(path, payload["digest"], scenarios)

    def for_split(self, split: str) -> tuple[EA08Scenario, ...]:
        if split not in ("train", "validation", "test"):
            raise ValueError("unknown EA08 split")
        return tuple(row for row in self.scenarios if row.split == split)

    def for_category(self, split: str, category: str) -> tuple[EA08Scenario, ...]:
        return tuple(row for row in self.for_split(split) if row.category == category)

    def find(self, scenario_id: str, split: str) -> EA08Scenario:
        if type(scenario_id) is not str:
            raise ValueError("scenario_id must be a string")
        for row in self.for_split(split):
            if row.scenario_id == scenario_id:
                return row
        raise ValueError("scenario is absent from the selected EA08 split")


def _find(layouts, layout_id: str, split: str):
    if type(layout_id) is not str:
        raise ValueError("layout_id must be a string")
    for row in layouts:
        if row.layout_id == layout_id and row.split == split:
            return row
    raise ValueError("layout is absent from the selected suite split")
