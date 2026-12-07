"""Versioned city-capture rewards and bounded potential-based feedback."""

from dataclasses import dataclass

from engine.rules import STANDARD_RULES, Ruleset
from engine.state import StateSnapshot
from engine.types import Outcome, Owner
from rl.approach import approach_progress
from rl.config import AgentConfig

CAPTURE_TURN_BONUS = 0.03
TIMEOUT_DAMAGE_CREDIT = 0.25
DISTANCE_WEIGHT = 0.10
FRIENDLY_HEALTH_WEIGHT = 0.04
ENEMY_REMOVAL_WEIGHT = 0.04
TERMINAL_FRIENDLY_SURVIVAL = 0.01
TERMINAL_ENEMY_REMOVAL = 0.01

DISTANCE_PRESETS = frozenset(("turn-distance-v1", "turn-tactics-v1"))
UNIT_PRESETS = frozenset(("turn-units-v1", "turn-tactics-v1"))


def reward_parameters(config: AgentConfig) -> dict:
    """Resolved reward contract, recorded alongside the named preset."""
    result = {
        "preset": config.reward_preset,
        "gamma": config.gamma,
        "shaping_weight": config.shaping_weight,
        "capture_turn_bonus": CAPTURE_TURN_BONUS
        if config.reward_preset != "legacy"
        else 0.0,
        "timeout_damage_credit": TIMEOUT_DAMAGE_CREDIT
        if config.reward_preset != "legacy"
        else 0.0,
    }
    if config.reward_preset in DISTANCE_PRESETS | UNIT_PRESETS:
        result.update(
            reward_contract_version=5
            if config.reward_preset == "turn-tactics-v1"
            else 4,
            distance_weight=DISTANCE_WEIGHT
            if config.reward_preset in DISTANCE_PRESETS
            else 0.0,
            friendly_health_weight=FRIENDLY_HEALTH_WEIGHT
            if config.reward_preset in UNIT_PRESETS
            else 0.0,
            enemy_removal_weight=ENEMY_REMOVAL_WEIGHT
            if config.reward_preset in UNIT_PRESETS
            else 0.0,
            terminal_friendly_survival=TERMINAL_FRIENDLY_SURVIVAL
            if config.reward_preset in UNIT_PRESETS
            else 0.0,
            terminal_enemy_removal=TERMINAL_ENEMY_REMOVAL
            if config.reward_preset in UNIT_PRESETS
            else 0.0,
        )
    return result


def _enemy_cities(snapshot: StateSnapshot, objective_city_id: int | None) -> list:
    cities = [
        city
        for city in snapshot.cities
        if city.owner == Owner.DEFENDER
        and (objective_city_id is None or city.id == objective_city_id)
    ]
    if objective_city_id is not None and not cities:
        raise ValueError("designated enemy city is absent")
    return cities


def _unit_fractions(snapshot: StateSnapshot) -> tuple[float, float, float]:
    """Initial rosters are fixed in the current engine, including dead records."""
    friendly = [unit for unit in snapshot.units if unit.owner == Owner.ATTACKER]
    enemy = [unit for unit in snapshot.units if unit.owner == Owner.DEFENDER]
    health = (
        sum(unit.hp / unit.max_hp for unit in friendly) / len(friendly)
        if friendly
        else 0.0
    )
    survival = sum(unit.alive for unit in friendly) / len(friendly) if friendly else 0.0
    destruction = sum(not unit.alive for unit in enemy) / len(enemy) if enemy else 0.0
    return health, survival, destruction


def terminal_score(
    snapshot: StateSnapshot,
    action_count: int,
    config: AgentConfig,
    *,
    objective_city_id: int | None = None,
) -> float:
    """Return the terminal score; legacy pays it without time compensation."""
    if type(action_count) is not int or action_count < 1:
        raise ValueError("terminal action_count must be a positive integer")
    cities = _enemy_cities(snapshot, objective_city_id)
    if not cities:
        raise ValueError("terminal score requires an enemy city")
    match snapshot.outcome:
        case Outcome.CITY_CAPTURED:
            if config.reward_preset == "legacy":
                return 1.0
            score = 1 + CAPTURE_TURN_BONUS * (snapshot.turn_limit - snapshot.turn)
        case Outcome.TURN_LIMIT:
            if config.reward_preset == "legacy":
                return -1.0
            score = -1 + TIMEOUT_DAMAGE_CREDIT * max(
                1 - city.hp / city.max_hp for city in cities
            )
        case Outcome.ATTACKERS_DESTROYED:
            score = -1.0
        case _:
            raise ValueError("terminal_score requires a terminal snapshot")
    if config.reward_preset in UNIT_PRESETS:
        _, survival, destruction = _unit_fractions(snapshot)
        score += (
            TERMINAL_FRIENDLY_SURVIVAL * survival + TERMINAL_ENEMY_REMOVAL * destruction
        )
    return score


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


def potential(
    snapshot: StateSnapshot,
    config: AgentConfig,
    *,
    rules: Ruleset = STANDARD_RULES,
    objective_city_id: int | None = None,
) -> float:
    if snapshot.outcome is not None:
        return 0.0
    cities = _enemy_cities(snapshot, objective_city_id)
    damage = max(
        (1 - city.hp / city.max_hp for city in cities if city.active), default=0.0
    )
    value = config.shaping_weight * damage
    if config.reward_preset in DISTANCE_PRESETS:
        value += DISTANCE_WEIGHT * approach_progress(
            snapshot, rules=rules, objective_city_id=objective_city_id
        )
    if config.reward_preset in UNIT_PRESETS:
        health, _, destruction = _unit_fractions(snapshot)
        value += FRIENDLY_HEALTH_WEIGHT * health
        value += ENEMY_REMOVAL_WEIGHT * destruction
    return value


def transition_reward(
    before: StateSnapshot,
    after: StateSnapshot,
    config: AgentConfig,
    *,
    action_count: int,
    rules: Ruleset = STANDARD_RULES,
    objective_city_id: int | None = None,
) -> RewardBreakdown:
    if before.outcome is not None:
        raise ValueError("cannot reward an action after episode termination")
    if type(action_count) is not int or action_count < 1:
        raise ValueError("action_count must be a positive integer")
    if config.reward_preset in DISTANCE_PRESETS | UNIT_PRESETS and (
        tuple(unit.id for unit in before.units)
        != tuple(unit.id for unit in after.units)
    ):
        raise ValueError("unit reward requires a fixed episode roster")
    score = (
        None
        if after.outcome is None
        else terminal_score(
            after, action_count, config, objective_city_id=objective_city_id
        )
    )
    compensation = (
        None
        if score is None
        else 1.0
        if config.reward_preset == "legacy"
        else config.gamma ** (1 - action_count)
    )
    task = 0.0 if score is None else score * compensation
    first = potential(before, config, rules=rules, objective_city_id=objective_city_id)
    second = potential(after, config, rules=rules, objective_city_id=objective_city_id)
    return RewardBreakdown(
        task, config.gamma * second - first, first, second, score, compensation
    )
