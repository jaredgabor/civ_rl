"""Pure, deterministic legal-action discovery for the passive-city benchmark."""

from engine.actions import (
    Action,
    EndTurn,
    IllegalAction,
    MeleeAttack,
    Move,
    RangedAttack,
)
from engine.movement import movement_quote
from engine.state import GameState
from engine.types import Owner, TargetKind
from engine.visibility import has_line_of_sight


def attack_actions_for_unit(state: GameState, unit_id: int) -> tuple[Action, ...]:
    """Return city attacks only; unit combat and active defenders are deferred."""
    if state.outcome is not None or state.active_owner != Owner.ATTACKER:
        return ()
    if type(unit_id) is not int or unit_id not in state.units.live_ids(
        state.active_owner
    ):
        return ()
    unit = state.units.view(unit_id)
    if unit.attacked or unit.movement_remaining < state.rules.min_movement_to_attack:
        return ()
    unit_type = state.rules.unit(unit.kind)
    attacks: list[Action] = []
    for city_id in state.cities.active_ids(Owner.DEFENDER):
        city = state.cities.view(city_id)
        distance = state.map.distance(unit.position, city.position)
        if unit_type.attack_range == 0:
            if distance == 1:
                attacks.append(MeleeAttack(unit_id, TargetKind.CITY, city_id))
        elif 1 <= distance <= unit_type.attack_range and has_line_of_sight(
            state.map, unit.position, city.position
        ):
            attacks.append(RangedAttack(unit_id, TargetKind.CITY, city_id))
    return tuple(attacks)


def legal_actions(state: GameState) -> tuple[Action, ...]:
    """Stable unit-ID/neighbor/city-ID ordering; EndTurn is always last.

    This list is not a persistent action catalog. A wrapper may construct a
    state-local candidate list from it, but an index is meaningful only with
    the exact list identity for that decision.
    """
    if state.outcome is not None or state.active_owner != Owner.ATTACKER:
        return ()
    actions: list[Action] = []
    for unit_id in state.units.live_ids(Owner.ATTACKER):
        unit = state.units.view(unit_id)
        for destination in state.map.get_neighbors(*unit.position):
            if movement_quote(state, unit_id, destination) is not None:
                actions.append(Move(unit_id, destination))
        actions.extend(attack_actions_for_unit(state, unit_id))
    actions.append(EndTurn(Owner.ATTACKER))
    return tuple(actions)


def require_legal_action(state: GameState, action: Action) -> None:
    """Raise a structured error for requests absent from current legality."""
    if state.outcome is not None:
        raise IllegalAction(action, "terminal", "episode has ended")
    if state.active_owner != Owner.ATTACKER:
        raise IllegalAction(action, "inactive_side", "defender turn is automatic")
    if action not in legal_actions(state):
        raise IllegalAction(action, "not_legal", "action is absent from legal actions")
