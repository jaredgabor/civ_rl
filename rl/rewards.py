"""Pure capture objective and potential-based city-damage feedback."""

from dataclasses import dataclass

from engine.state import StateSnapshot
from engine.types import Outcome
from rl.config import AgentConfig


@dataclass(frozen=True, slots=True)
class RewardBreakdown:
    task: float
    shaping: float
    potential_before: float
    potential_after: float

    @property
    def total(self) -> float:
        return self.task + self.shaping


def potential(snapshot: StateSnapshot, config: AgentConfig) -> float:
    if snapshot.outcome is not None:
        return 0.0
    city = snapshot.cities[0]
    return config.shaping_weight * (1 - city.hp / city.max_hp)


def transition_reward(
    before: StateSnapshot, after: StateSnapshot, config: AgentConfig
) -> RewardBreakdown:
    if before.outcome is not None:
        raise ValueError("cannot reward an action after episode termination")
    task = {
        None: 0.0,
        Outcome.CITY_CAPTURED: 1.0,
        Outcome.ATTACKERS_DESTROYED: -1.0,
        Outcome.TURN_LIMIT: -1.0,
    }[after.outcome]
    first, second = potential(before, config), potential(after, config)
    return RewardBreakdown(task, config.gamma * second - first, first, second)
