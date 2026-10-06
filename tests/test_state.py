"""Game-state ownership, copy isolation, and invariant checks."""

from dataclasses import FrozenInstanceError

import pytest

from engine.cities import CityStates
from engine.map import HexMap
from engine.state import GameState
from engine.types import Outcome, Owner, UnitKind
from engine.units import UnitStates


def make_state(seed: int = 17) -> GameState:
    """Minimal valid city-only defender fixture for state tests."""
    hex_map = HexMap(6, 6)
    units = UnitStates()
    units.spawn(Owner.ATTACKER, UnitKind.WARRIOR, (0, 0))
    cities = CityStates()
    cities.spawn(Owner.DEFENDER, (3, 3))
    return GameState(hex_map, units, cities, seed=seed)


def test_valid_state_owns_inputs_and_rng_is_seeded() -> None:
    hex_map = HexMap(6, 6)
    units = UnitStates()
    units.spawn(Owner.ATTACKER, UnitKind.WARRIOR, (0, 0))
    cities = CityStates()
    cities.spawn(Owner.DEFENDER, (3, 3))
    state = GameState(hex_map, units, cities, seed=11)
    hex_map.set_tile((0, 1), 3)
    units.damage(0, 10)
    cities.damage(0, 20)
    assert state.units.view(0).hp == 100
    assert state.cities.view(0).hp == 100
    assert state.map.movement_cost((0, 1)) == 1
    assert state.snapshot() == make_state(seed=11).snapshot()


def test_copy_snapshot_and_occupancy_exclude_dead() -> None:
    state = make_state()
    copy = state.copy()
    snapshot = state.snapshot()
    assert copy.snapshot() == snapshot
    assert copy.rng.integers(1000) == state.rng.integers(1000)
    copy.units.kill(0)
    assert copy.unit_at((0, 0)) is None
    assert state.unit_at((0, 0)) == 0
    assert state.city_at((3, 3)) == 0
    assert snapshot.units[0].alive
    with pytest.raises(FrozenInstanceError):
        snapshot.turn = 4  # type: ignore[misc]
    copy.cities.damage(0, 10)
    assert state.cities.view(0).hp == 100
    assert state.snapshot().units == snapshot.units


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        (lambda s: s.units.unit_position.__setitem__((0, 0), 9), "out of bounds"),
        (lambda s: s.units.unit_hp.__setitem__(0, 101), "unit 0 HP"),
        (lambda s: s.units.unit_movement_remaining.__setitem__(0, 3), "movement"),
        (lambda s: s.units.unit_alive.__setitem__(0, False), "alive flag"),
        (lambda s: s.units.unit_owner.__setitem__(0, 9), "invalid owner"),
        (lambda s: s.units.unit_type.__setitem__(0, 9), "invalid owner or type"),
        (lambda s: s.cities.city_hp.__setitem__(0, -1), "city 0 HP"),
        (
            lambda s: s.cities.city_location.__setitem__((0, 0), 9),
            "city 0 is out of bounds",
        ),
        (lambda s: s.cities.city_owner.__setitem__(0, 9), "invalid owner"),
        (lambda s: setattr(s, "active_owner", 9), "active owner"),
        (lambda s: setattr(s, "turn", 21), "turn exceeds"),
        (lambda s: setattr(s, "outcome", Outcome.CITY_CAPTURED), "capture outcome"),
        (
            lambda s: setattr(s, "outcome", Outcome.ATTACKERS_DESTROYED),
            "destroyed outcome",
        ),
        (lambda s: setattr(s, "outcome", Outcome.TURN_LIMIT), "turn-limit outcome"),
    ],
)
def test_validation_rejects_invalid_fields(mutation, error: str) -> None:
    state = make_state()
    mutation(state)
    with pytest.raises(ValueError, match=error):
        state.validate()


def test_validation_rejects_duplicate_units_and_cities() -> None:
    state = make_state()
    second = state.units.spawn(Owner.ATTACKER, UnitKind.SLINGER, (0, 0))
    assert second == 1
    with pytest.raises(ValueError, match="duplicate unit occupancy"):
        state.validate()
    state.units.unit_position[second] = (0, 1)
    state.cities.spawn(Owner.DEFENDER, (3, 3))
    with pytest.raises(ValueError, match="duplicate city position"):
        state.validate()


def test_validation_rejects_unit_city_overlap_and_invalid_terminal() -> None:
    state = make_state()
    state.units.unit_position[0] = (3, 3)
    with pytest.raises(ValueError, match="overlaps a unit"):
        state.validate()
    state.units.unit_position[0] = (0, 0)
    state.cities.damage(0, 100)
    state.cities.capture(0)
    with pytest.raises(ValueError, match="terminal outcome"):
        state.validate()
    state.outcome = Outcome.CITY_CAPTURED
    state.validate()


def test_map_is_static_and_snapshot_contains_no_array_aliases() -> None:
    state = make_state()
    snapshot = state.snapshot()
    assert isinstance(snapshot.terrain, tuple)
    assert isinstance(snapshot.terrain[0], tuple)
    with pytest.raises(RuntimeError, match="frozen"):
        state.map.set_tile((1, 1), 3)
    terrain = state.map.terrain
    terrain[0, 0] = 3
    assert state.map.movement_cost((0, 0)) == 1
    assert snapshot.terrain[0][0] == 2
