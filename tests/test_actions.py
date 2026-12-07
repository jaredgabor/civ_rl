"""Typed records, pure movement quoting, and deterministic legal discovery."""

from dataclasses import FrozenInstanceError

import pytest

from engine.actions import (
    CaptureEvent,
    DamageEvent,
    DeathEvent,
    EndTurn,
    HealEvent,
    IllegalAction,
    MeleeAttack,
    Move,
    MoveEvent,
    PhaseEvent,
    RangedAttack,
    TerminalEvent,
    TurnEvent,
)
from engine.cities import CityStates
from engine.legal import attack_actions_for_unit, legal_actions, require_legal_action
from engine.map import HexMap
from engine.movement import MovementQuote, movement_quote
from engine.state import GameState
from engine.types import (
    EventKind,
    Feature,
    Outcome,
    Owner,
    TargetKind,
    Terrain,
    UnitKind,
)
from engine.units import UnitStates
from engine.visibility import intermediate_tiles


def make_state(hex_map: HexMap | None = None) -> GameState:
    units = UnitStates()
    units.spawn(Owner.ATTACKER, UnitKind.WARRIOR, (2, 1))
    units.spawn(Owner.ATTACKER, UnitKind.SLINGER, (2, 3))
    units.spawn(Owner.ATTACKER, UnitKind.ARCHER, (0, 2))
    units.spawn(Owner.DEFENDER, UnitKind.WARRIOR, (5, 5))
    cities = CityStates()
    cities.spawn(Owner.DEFENDER, (2, 2))
    return GameState(hex_map or HexMap(6, 6), units, cities, seed=42)


def test_action_discovery_is_stable_pure_and_city_only() -> None:
    state = make_state()
    before = state.snapshot()
    actions = legal_actions(state)
    assert actions == legal_actions(state)
    assert state.snapshot() == before  # Includes RNG state.
    assert actions[-1] == EndTurn(Owner.ATTACKER)
    assert actions[0] == Move(0, (2, 0))
    assert actions.index(MeleeAttack(0, TargetKind.CITY, 0)) < actions.index(
        Move(1, (2, 4))
    )
    assert RangedAttack(1, TargetKind.CITY, 0) in actions
    assert RangedAttack(2, TargetKind.CITY, 0) in actions
    assert not any(
        isinstance(action, (MeleeAttack, RangedAttack))
        and action.target_kind == TargetKind.UNIT
        for action in actions
    )
    assert not any(
        isinstance(action, Move) and action.unit_id == 3 for action in actions
    )


def test_attack_legality_checks_owner_life_budget_and_duplicate_attack() -> None:
    state = make_state()
    assert attack_actions_for_unit(state, 3) == ()  # Inactive defender.
    assert attack_actions_for_unit(state, 99) == ()
    assert attack_actions_for_unit(state, 0) == (MeleeAttack(0, TargetKind.CITY, 0),)
    state.units.unit_attacked[0] = True
    assert attack_actions_for_unit(state, 0) == ()
    state.units.unit_attacked[0] = False
    state.units.unit_movement_remaining[0] = 0
    assert attack_actions_for_unit(state, 0) == ()
    state.units.kill(1)
    assert attack_actions_for_unit(state, 1) == ()
    assert not any(
        getattr(action, "unit_id", None) == 1 for action in legal_actions(state)
    )
    assert EndTurn(Owner.ATTACKER) in legal_actions(state)


def test_captured_city_is_not_a_target_but_zero_hp_active_city_is() -> None:
    state = make_state()
    state.cities.spawn(Owner.DEFENDER, (4, 4))
    state.cities.damage(0, 100)
    assert MeleeAttack(0, TargetKind.CITY, 0) in legal_actions(state)
    state.cities.capture(0)
    assert MeleeAttack(0, TargetKind.CITY, 0) not in legal_actions(state)
    assert EndTurn(Owner.ATTACKER) in legal_actions(state)


def test_range_and_line_of_sight_blocking() -> None:
    hex_map = HexMap(6, 6)
    for index, blocker in enumerate(intermediate_tiles(hex_map, (0, 2), (2, 2))):
        hex_map.set_tile(
            blocker,
            Terrain.MOUNTAINS if index == 0 else Terrain.HILLS,
        )
    state = make_state(hex_map)
    assert RangedAttack(2, TargetKind.CITY, 0) not in legal_actions(state)
    assert RangedAttack(1, TargetKind.CITY, 0) in legal_actions(state)
    for blocker in intermediate_tiles(hex_map, (0, 2), (2, 2)):
        hex_map.set_tile(blocker, Terrain.PLAINS, Feature.NONE)
    hex_map.set_tile((1, 2), Terrain.PLAINS, Feature.WOODS)
    assert RangedAttack(2, TargetKind.CITY, 0) in legal_actions(make_state(hex_map))
    state.units.unit_position[2] = (5, 0)
    assert RangedAttack(2, TargetKind.CITY, 0) not in legal_actions(state)


def test_river_crossing_spends_all_movement_only_from_full_budget() -> None:
    hex_map = HexMap(6, 6, rivers=[((2, 1), (2, 0))])
    state = make_state(hex_map)
    assert movement_quote(state, 0, (2, 0)) == MovementQuote(3, 0, True)
    assert Move(0, (2, 0)) in legal_actions(state)
    state.units.unit_movement_remaining[0] = 1
    assert movement_quote(state, 0, (2, 0)) is None
    assert Move(0, (2, 0)) not in legal_actions(state)
    state.units.unit_movement_remaining[0] = 2
    state.units.unit_moved[0] = True
    assert movement_quote(state, 0, (2, 0)) is None
    wooded = HexMap(6, 6, rivers=[((2, 1), (2, 0))])
    wooded.set_tile((2, 0), Terrain.HILLS, Feature.WOODS)
    assert movement_quote(make_state(wooded), 0, (2, 0)) == MovementQuote(4, 0, True)


def test_movement_rejects_occupied_city_terrain_and_nonadjacent() -> None:
    state = make_state()
    assert movement_quote(state, 0, (2, 2)) is None  # City tile.
    assert movement_quote(state, 0, (5, 5)) is None
    assert movement_quote(state, 0, (9, 9)) is None
    assert movement_quote(state, 0, (0, 0)) is None
    state.units.unit_position[1] = (2, 0)
    assert movement_quote(state, 0, (2, 0)) is None
    mountain = HexMap(6, 6)
    mountain.set_tile((2, 0), Terrain.MOUNTAINS)
    assert movement_quote(make_state(mountain), 0, (2, 0)) is None
    hill = HexMap(6, 6)
    hill.set_tile((2, 0), Terrain.HILLS)
    assert movement_quote(make_state(hill), 0, (2, 0)) == MovementQuote(2, 0, False)


def test_active_defender_and_terminal_states_offer_expected_actions() -> None:
    state = make_state()
    state.active_owner = Owner.DEFENDER
    assert Move(3, (5, 4)) in legal_actions(state)
    assert EndTurn(Owner.DEFENDER) in legal_actions(state)
    with pytest.raises(IllegalAction) as error:
        require_legal_action(state, EndTurn(Owner.ATTACKER))
    assert error.value.code == "not_legal"
    state.active_owner = Owner.ATTACKER
    state.cities.damage(0, 100)
    state.cities.capture(0)
    state.outcome = Outcome.CITY_CAPTURED
    assert legal_actions(state) == ()
    with pytest.raises(IllegalAction) as error:
        require_legal_action(state, EndTurn(Owner.ATTACKER))
    assert error.value.code == "terminal"


def test_structured_rejection_and_records_are_immutable() -> None:
    state = make_state()
    before = state.snapshot()
    illegal = Move(3, (5, 4))
    with pytest.raises(IllegalAction) as error:
        require_legal_action(state, illegal)
    assert (error.value.action, error.value.code) == (illegal, "not_legal")
    assert state.snapshot() == before
    events = (
        MoveEvent(1, 0, (2, 1), (2, 0), 1, 2, 1),
        DamageEvent(1, TargetKind.CITY, 0, 10, 100, 90),
        DeathEvent(1, 0, (2, 0)),
        HealEvent(1, TargetKind.CITY, 0, 10, 90, 100),
        TurnEvent(1, 1, 2),
        PhaseEvent(1, Owner.DEFENDER, 2),
        CaptureEvent(1, 0, 0, (2, 2)),
        TerminalEvent(1, Outcome.CITY_CAPTURED),
    )
    assert tuple(event.kind for event in events) == tuple(EventKind)
    with pytest.raises(FrozenInstanceError):
        events[0].unit_id = 10  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        illegal.unit_id = 0  # type: ignore[misc]
