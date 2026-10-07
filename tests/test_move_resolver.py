"""Focused movement transition tests, including river exceptions."""

import pytest

from engine.actions import EndTurn, IllegalAction, Move, MoveEvent
from engine.cities import CityStates
from engine.map import HexMap
from engine.move_resolver import resolve_move
from engine.state import GameState
from engine.types import Feature, Owner, Terrain, UnitKind
from engine.units import UnitStates


def make_state(hex_map: HexMap | None = None) -> GameState:
    units = UnitStates()
    units.spawn(Owner.ATTACKER, UnitKind.WARRIOR, (2, 1))
    units.spawn(Owner.ATTACKER, UnitKind.SLINGER, (3, 1))
    cities = CityStates()
    cities.spawn(Owner.DEFENDER, (2, 2))
    return GameState(hex_map or HexMap(6, 6), units, cities)


def test_ordinary_move_changes_only_intended_fields_and_emits_event() -> None:
    state = make_state()
    before = state.snapshot()
    event = resolve_move(state, Move(0, (2, 0)), action_id=7)
    assert event == MoveEvent(7, 0, (2, 1), (2, 0), 1, 2, 1)
    assert state.units.view(0).position == (2, 0)
    assert state.units.view(0).movement_remaining == 1
    assert state.units.view(0).moved
    assert state.units.view(1) == before.units[1]
    assert state.map.terrain_at((2, 0)) == Terrain.PLAINS
    state.validate()


@pytest.mark.parametrize(
    "terrain,feature",
    [
        (Terrain.HILLS, Feature.NONE),
        (Terrain.PLAINS, Feature.WOODS),
        (Terrain.HILLS, Feature.WOODS),
    ],
)
def test_hills_and_woods_cost_two_nonadditively(terrain, feature) -> None:
    hex_map = HexMap(6, 6)
    hex_map.set_tile((2, 0), terrain, feature)
    state = make_state(hex_map)
    event = resolve_move(state, Move(0, (2, 0)), 0)
    assert (event.cost, event.movement_after) == (2, 0)


def test_river_crossing_from_full_budget_spends_remaining_movement() -> None:
    hex_map = HexMap(6, 6, rivers=[((2, 1), (2, 0))])
    state = make_state(hex_map)
    event = resolve_move(state, Move(0, (2, 0)), 0)
    assert (event.cost, event.movement_before, event.movement_after) == (3, 2, 0)
    assert state.units.view(0).position == (2, 0)
    assert state.units.view(0).moved
    state.validate()


def test_river_crossing_after_spending_movement_is_rejected_unchanged() -> None:
    hex_map = HexMap(6, 6, rivers=[((2, 1), (2, 0))])
    state = make_state(hex_map)
    state.units.unit_movement_remaining[0] = 1
    state.units.unit_moved[0] = True
    before = state.snapshot()
    with pytest.raises(IllegalAction, match="not_legal"):
        resolve_move(state, Move(0, (2, 0)), 0)
    assert state.snapshot() == before


@pytest.mark.parametrize(
    "action",
    [
        Move(0, (2, 2)),  # City tile.
        Move(0, (3, 1)),  # Occupied by unit.
        Move(0, (5, 5)),  # Not adjacent.
        Move(0, (-1, 0)),
        Move(0, (6, 0)),
        Move(99, (2, 0)),
        Move(1, (3, 2)),  # Wrong unit tested below after making it inactive.
    ],
)
def test_illegal_moves_leave_deep_snapshot_unchanged(action: Move) -> None:
    state = make_state()
    if action.unit_id == 1:
        state.units.unit_owner[1] = Owner.DEFENDER
    before = state.snapshot()
    with pytest.raises(IllegalAction):
        resolve_move(state, action, 4)
    assert state.snapshot() == before


@pytest.mark.parametrize("terrain", [Terrain.OCEAN, Terrain.MOUNTAINS])
def test_impassable_destination_is_rejected(terrain: Terrain) -> None:
    hex_map = HexMap(6, 6)
    hex_map.set_tile((2, 0), terrain)
    state = make_state(hex_map)
    before = state.snapshot()
    with pytest.raises(IllegalAction):
        resolve_move(state, Move(0, (2, 0)), 0)
    assert state.snapshot() == before


def test_exhausted_and_inactive_side_are_rejected() -> None:
    state = make_state()
    state.units.unit_movement_remaining[0] = 0
    before = state.snapshot()
    with pytest.raises(IllegalAction):
        resolve_move(state, Move(0, (2, 0)), 0)
    assert state.snapshot() == before
    state.active_owner = Owner.DEFENDER
    before = state.snapshot()
    with pytest.raises(IllegalAction, match="inactive_side"):
        resolve_move(state, Move(0, (2, 0)), 0)
    assert state.snapshot() == before
    with pytest.raises(IllegalAction, match="wrong_type"):
        resolve_move(state, EndTurn(Owner.DEFENDER), 0)  # type: ignore[arg-type]


def test_dead_unit_cannot_move_or_occupy_its_old_tile() -> None:
    state = make_state()
    state.units.kill(0)
    before = state.snapshot()
    with pytest.raises(IllegalAction):
        resolve_move(state, Move(0, (2, 0)), 0)
    assert state.snapshot() == before
    assert state.unit_at((2, 1)) is None


def test_second_step_uses_remaining_budget() -> None:
    state = make_state()
    resolve_move(state, Move(0, (2, 0)), 0)
    event = resolve_move(state, Move(0, (1, 0)), 1)
    assert (event.movement_before, event.movement_after) == (1, 0)
    state.validate()
