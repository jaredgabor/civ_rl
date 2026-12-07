"""Antisymmetric, finite-horizon rewards for general matches."""

from __future__ import annotations

from dataclasses import dataclass

from engine.game import Game
from engine.matches import MatchReason, MatchResult, MatchSpec, ObjectiveKind, opponent
from engine.state import GameState
from engine.types import Owner

MATCH_REWARD_VERSION = 1
HP_WEIGHT = 0.10
SURVIVAL_WEIGHT = 0.10
CITY_WEIGHT = 0.10
EARLY_WIN_BONUS = 0.10


@dataclass(frozen=True, slots=True)
class RewardParts:
    potential_change: float
    terminal_payoff: float

    @property
    def total(self) -> float:
        return self.potential_change + self.terminal_payoff


def _initial_roster(spec: MatchSpec, owner: Owner) -> tuple[int, int]:
    placed = [unit for unit in spec.units if unit.owner == owner]
    maximum = sum(spec.rules.unit(unit.kind).max_hp for unit in placed)
    return len(placed), maximum


def _unit_fraction(state: GameState, owner: Owner) -> tuple[float, float]:
    count, maximum = _initial_roster(state.match_spec, owner)
    current_hp = sum(
        state.units.view(unit_id).hp for unit_id in state.units.live_ids(owner)
    )
    return current_hp / maximum, len(state.units.live_ids(owner)) / count


def _city_term(state: GameState, owner: Owner) -> float:
    spec = state.match_spec
    target_ids = {
        objective.target_city_id
        for objective in spec.objectives
        if objective.kind in (ObjectiveKind.CAPTURE_CITY, ObjectiveKind.DEFEND_CITY)
    }
    result = 0.0
    for city_id in target_ids:
        city = state.cities.view(city_id)
        damage = 1.0 - city.hp / city.max_hp
        result += CITY_WEIGHT * damage * (1 if city.owner != owner else -1)
    return result


def potential(state: GameState, owner: Owner) -> float:
    """Zero at terminal; exact negative of the opposing team's potential."""
    if state.match_spec is None:
        raise ValueError("match rewards require a general match")
    if state.match_result is not None:
        return 0.0
    own_hp, own_alive = _unit_fraction(state, owner)
    enemy_hp, enemy_alive = _unit_fraction(state, opponent(owner))
    return (
        HP_WEIGHT * (own_hp - enemy_hp)
        + SURVIVAL_WEIGHT * (own_alive - enemy_alive)
        + _city_term(state, owner)
    )


def terminal_payoff(result: MatchResult | None, spec: MatchSpec, owner: Owner) -> float:
    if result is None or result.winner is None:
        return 0.0
    decisive = result.reason not in (
        MatchReason.SURVIVAL,
        MatchReason.DEFENSE,
        MatchReason.DEADLINE,
        MatchReason.ACTION_LIMIT,
    )
    # Objective termination happens within the current round; no bonus is due
    # for survival/defense adjudicated after the final completed round.
    completed_rounds = max(0, result.round - 1)
    bonus = (
        EARLY_WIN_BONUS * max(0.0, 1.0 - completed_rounds / spec.turn_limit)
        if decisive
        else 0.0
    )
    return (1.0 + bonus) * (1 if result.winner == owner else -1)


def transition_reward(before: GameState, after: GameState, owner: Owner) -> RewardParts:
    if before.match_spec is None or before.match_spec != after.match_spec:
        raise ValueError("reward states must belong to the same general match")
    if before.match_result is not None:
        raise ValueError("cannot reward an action after termination")
    return RewardParts(
        potential_change=potential(after, owner) - potential(before, owner),
        terminal_payoff=terminal_payoff(after.match_result, after.match_spec, owner),
    )


def game_reward(game: Game, before: GameState, owner: Owner) -> RewardParts:
    return transition_reward(before, game.state, owner)
