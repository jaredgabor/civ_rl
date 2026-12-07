"""Versioned, serializable settings shared by the wrapper and policy."""

import math
from dataclasses import asdict, dataclass, fields

OBSERVATION_VERSION = 3
LEGACY_OBSERVATION_VERSION = 2
ACTION_VERSION = 1
REWARD_VERSION = 3
CONFIG_VERSION = 2
ACTION_COUNT_FEATURE_SCALE = 140
EVALUATION_ACTION_LIMIT = 1_000
REWARD_PRESETS = (
    "legacy",
    "turn-damage-v2",
    "turn-distance-v1",
    "turn-units-v1",
    "turn-tactics-v1",
)


def contract_versions(
    *, observation_version: int = OBSERVATION_VERSION
) -> dict[str, int]:
    if observation_version not in (LEGACY_OBSERVATION_VERSION, OBSERVATION_VERSION):
        raise ValueError("unsupported observation contract version")
    return {
        "config": CONFIG_VERSION,
        "observation": observation_version,
        "action": ACTION_VERSION,
        "reward": REWARD_VERSION,
    }


def contracts_compatible_for_reward_upgrade(actual: dict, expected: dict) -> bool:
    """Accept the one approved historical reward transition.

    Reward-v2 and reward-v3 use the same policy inputs and outputs. Version 3 only
    removes reward's action-count bonus and its 140-action validation bound.
    """
    if actual == expected:
        return True
    historical = dict(expected)
    historical["reward"] = 2
    return actual == historical


def contracts_compatible_for_entity_upgrade(actual: dict, expected: dict) -> bool:
    """Accept exact/resolved rewards or the shape-preserving EA08→D05 schema.

    This does not authorize arbitrary entity schema changes. D05 only assigns
    meanings to two existing city features and enables defended candidates;
    policy tensor dimensions and optimizer parameter identities are unchanged.
    """
    if contracts_compatible_for_reward_upgrade(actual, expected):
        return True
    if not isinstance(actual, dict) or not isinstance(expected, dict):
        return False
    if expected.get("observation") != 6 or expected.get("entity_schema") != 2:
        return False
    historical = dict(expected)
    historical.update(
        observation=5,
        entity_schema=1,
        action=3,
        candidate_snapshot=2,
    )
    return contracts_compatible_for_reward_upgrade(actual, historical)


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Approved starting settings; gamma is shared with potential shaping."""

    version: int = CONFIG_VERSION
    gamma: float = 0.99
    shaping_weight: float = 0.5
    reward_preset: str = "turn-damage-v2"
    hidden_sizes: tuple[int, ...] = (64, 64)
    learning_rate: float = 0.0003
    n_envs: int = 4
    n_steps: int = 256
    batch_size: int = 64
    n_epochs: int = 10
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    torch_threads: int = 1

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != CONFIG_VERSION:
            raise ValueError("unsupported RL config version")
        for name in ("n_envs", "n_steps", "batch_size", "n_epochs", "torch_threads"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            type(self.hidden_sizes) is not tuple
            or not self.hidden_sizes
            or any(type(value) is not int or value <= 0 for value in self.hidden_sizes)
        ):
            raise ValueError(
                "hidden_sizes must be a nonempty tuple of positive integers"
            )
        for name in (
            "gamma",
            "shaping_weight",
            "learning_rate",
            "gae_lambda",
            "clip_range",
            "ent_coef",
            "vf_coef",
            "max_grad_norm",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if value < 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.gamma != 0.99 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("gamma must be 0.99; gae_lambda must be in [0, 1]")
        if (
            type(self.reward_preset) is not str
            or self.reward_preset not in REWARD_PRESETS
        ):
            raise ValueError(f"reward_preset must be one of {REWARD_PRESETS}")
        if min(self.learning_rate, self.clip_range, self.max_grad_norm) <= 0:
            raise ValueError(
                "learning_rate, clip_range, and max_grad_norm must be positive"
            )
        rollout_size = self.n_envs * self.n_steps
        if self.batch_size < 2 or rollout_size % self.batch_size:
            raise ValueError("batch_size must be >= 2 and divide the rollout size")

    def to_dict(self) -> dict:
        result = asdict(self)
        result["hidden_sizes"] = list(self.hidden_sizes)
        return result

    @classmethod
    def from_dict(cls, value: dict) -> "AgentConfig":
        if not isinstance(value, dict) or set(value) != {
            field.name for field in fields(cls)
        }:
            raise ValueError("config must contain exactly the versioned config fields")
        data = dict(value)
        if type(data["hidden_sizes"]) is not list:
            raise ValueError("serialized hidden_sizes must be an array")
        data["hidden_sizes"] = tuple(data["hidden_sizes"])
        return cls(**data)


def validate_seed(seed: int) -> int:
    """Common range supported by NumPy, PyTorch, and the evaluation seed banks."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    return seed
