"""Versioned source selection for Step 1 episodes, separate from PPO settings."""

from dataclasses import asdict, dataclass, fields
from pathlib import Path

from rl.placement_suite import load_suite
from rl.placements import FAMILY, SPLITS, Placement

ENVIRONMENT_SPEC_VERSION = 1
ACCEPTED_SUITE_DIGEST = (
    "7202ad769defe1cec856b88df3ae6d365f40082000351253521dbf0ecc71f098"
)


@dataclass(frozen=True, slots=True)
class EnvironmentSpec:
    version: int = ENVIRONMENT_SPEC_VERSION
    mode: str = "canonical"
    family: str | None = None
    suite_digest: str | None = None
    split: str | None = None
    canonical_probability: float = 0.0

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != ENVIRONMENT_SPEC_VERSION:
            raise ValueError("unsupported environment specification version")
        if self.mode == "canonical":
            if (
                self.family,
                self.suite_digest,
                self.split,
                self.canonical_probability,
            ) != (
                None,
                None,
                None,
                0.0,
            ):
                raise ValueError("canonical mode cannot also select a placement suite")
        elif self.mode in ("fixed", "train_pool"):
            if self.family != FAMILY or self.suite_digest != ACCEPTED_SUITE_DIGEST:
                raise ValueError(
                    "placement mode requires the accepted family and digest"
                )
            if self.mode == "fixed":
                if self.split not in SPLITS or self.canonical_probability != 0.0:
                    raise ValueError(
                        "fixed mode requires one suite split and no mixture"
                    )
            elif self.split != "train" or self.canonical_probability != 0.1:
                raise ValueError("training pool requires train split and 10% canonical")
        else:
            raise ValueError("unknown environment mode")

    @classmethod
    def fixed(cls, split: str) -> "EnvironmentSpec":
        return cls(
            mode="fixed",
            family=FAMILY,
            suite_digest=ACCEPTED_SUITE_DIGEST,
            split=split,
        )

    @classmethod
    def train_pool(cls) -> "EnvironmentSpec":
        return cls(
            mode="train_pool",
            family=FAMILY,
            suite_digest=ACCEPTED_SUITE_DIGEST,
            split="train",
            canonical_probability=0.1,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: object) -> "EnvironmentSpec":
        if type(value) is not dict or set(value) != {item.name for item in fields(cls)}:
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
        payload, layouts = load_suite(path)
        if payload["digest"] != ACCEPTED_SUITE_DIGEST:
            raise ValueError("suite file is not the accepted Step 1 suite")
        return cls(path, payload["digest"], layouts)

    def for_split(self, split: str) -> tuple[Placement, ...]:
        if split not in SPLITS:
            raise ValueError("unknown placement split")
        return tuple(row for row in self.layouts if row.split == split)

    def find(self, layout_id: str, split: str) -> Placement:
        if type(layout_id) is not str:
            raise ValueError("layout_id must be a string")
        for row in self.layouts:
            if row.layout_id == layout_id and row.split == split:
                return row
        raise ValueError("layout is absent from the selected suite split")
