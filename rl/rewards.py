"""Pure capture objective and potential-based city-damage feedback."""

from dataclasses import dataclass

from engine.state import StateSnapshot
from engine.types import Outcome
from rl.config import MAX_LEGAL_ACTIONS, AgentConfig

CAPTURE_TURN_BONUS = 0.03
CAPTURE_ACTION_BONUS = 0.01
TIMEOUT_DAMAGE_CREDIT = 0.25


def reward_parameters(config: AgentConfig) -> dict:
    """Resolved reward contract, recorded alongside the named preset."""
    return {
        "preset": config.reward_preset,
        "gamma": config.gamma,
        "shaping_weight": config.shaping_weight,
        "capture_turn_bonus": CAPTURE_TURN_BONUS
        if config.reward_preset == "turn-damage-v2"
        else 0.0,
        "capture_action_bonus": CAPTURE_ACTION_BONUS
        if config.reward_preset == "turn-damage-v2"
        else 0.0,
        "timeout_damage_credit": TIMEOUT_DAMAGE_CREDIT
        if config.reward_preset == "turn-damage-v2"
        else 0.0,
    }


def terminal_score(
    snapshot: StateSnapshot, action_count: int, config: AgentConfig
) -> float:
    """Return the terminal score; legacy pays it without time compensation."""
    if type(action_count) is not int or not 1 <= action_count <= MAX_LEGAL_ACTIONS:
        raise ValueError("terminal action_count must be an integer in [1, 140]")
    city = snapshot.cities[0]
    match snapshot.outcome:
        case Outcome.CITY_CAPTURED:
            if config.reward_preset == "legacy":
                return 1.0
            return (
                1
                + CAPTURE_TURN_BONUS * (snapshot.turn_limit - snapshot.turn)
                + CAPTURE_ACTION_BONUS
                * (MAX_LEGAL_ACTIONS - action_count)
                / (MAX_LEGAL_ACTIONS - 1)
            )
        case Outcome.TURN_LIMIT:
            if config.reward_preset == "legacy":
                return -1.0
            return -1 + TIMEOUT_DAMAGE_CREDIT * (1 - city.hp / city.max_hp)
        case Outcome.ATTACKERS_DESTROYED:
            return -1.0
        case _:
            raise ValueError("terminal_score requires a terminal snapshot")


@dataclass(frozen=True, slots=True)
class RewardBreakdown:
    task: float
    shaping: float
    potential_before: float
    potential_after: float
    outcome_score: float | None = None
    compensation: float | None = None

    @property
    def total(self) -> float:
        return self.task + self.shaping


def potential(snapshot: StateSnapshot, config: AgentConfig) -> float:
    if snapshot.outcome is not None:
        return 0.0
    city = snapshot.cities[0]
    return config.shaping_weight * (1 - city.hp / city.max_hp)


def transition_reward(
    before: StateSnapshot,
    after: StateSnapshot,
    config: AgentConfig,
    *,
    action_count: int,
) -> RewardBreakdown:
    if before.outcome is not None:
        raise ValueError("cannot reward an action after episode termination")
    if type(action_count) is not int or not 1 <= action_count <= MAX_LEGAL_ACTIONS:
        raise ValueError("action_count must be an integer in [1, 140]")
    score = (
        None if after.outcome is None else terminal_score(after, action_count, config)
    )
    compensation = (
        None
        if score is None
        else 1.0
        if config.reward_preset == "legacy"
        else config.gamma ** (1 - action_count)
    )
    task = 0.0 if score is None else score * compensation
    first, second = potential(before, config), potential(after, config)
    return RewardBreakdown(
        task, config.gamma * second - first, first, second, score, compensation
    )
