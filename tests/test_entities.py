"""Lifecycle and snapshot contracts for array-backed entities."""

from dataclasses import FrozenInstanceError

import pytest

from engine.cities import CityStates
from engine.types import Owner, UnitKind
from engine.units import UnitStates


def test_unit_ids_survive_death_and_later_spawn() -> None:
    units = UnitStates(max_units=3)
    first = units.spawn(Owner.ATTACKER, UnitKind.WARRIOR, (0, 0))
    second = units.spawn(Owner.ATTACKER, UnitKind.SLINGER, (0, 1))
    assert (first, second) == (0, 1)
    assert units.damage(first, 500) == 100
    assert units.view(first).hp == 0
    assert not units.view(first).alive
    assert units.live_ids() == (second,)
    third = units.spawn(Owner.DEFENDER, UnitKind.ARCHER, (1, 0))
    assert third == 2
    assert units.live_ids() == (second, third)
    with pytest.raises(ValueError, match="capacity"):
        units.spawn(Owner.ATTACKER, UnitKind.WARRIOR, (2, 0))


def test_unit_damage_heal_and_begin_turn_are_bounded() -> None:
    units = UnitStates()
    attacker = units.spawn(Owner.ATTACKER, UnitKind.WARRIOR, (0, 0))
    defender = units.spawn(Owner.DEFENDER, UnitKind.SLINGER, (1, 0))
    assert units.damage(attacker, 15) == 15
    assert units.heal(attacker, 1000) == 15
    units.unit_movement_remaining[attacker] = 0
    units.unit_moved[attacker] = True
    units.unit_attacked[attacker] = True
    units.unit_movement_remaining[defender] = 1
    units.begin_turn(Owner.ATTACKER)
    assert (
        units.view(attacker).movement_remaining,
        units.view(attacker).moved,
        units.view(attacker).attacked,
    ) == (2, False, False)
    assert units.view(defender).movement_remaining == 1
    units.kill(attacker)
    units.begin_turn(Owner.ATTACKER)
    assert (units.view(attacker).hp, units.view(attacker).movement_remaining) == (0, 0)


def test_city_zero_hp_persists_and_can_heal_or_be_captured() -> None:
    cities = CityStates()
    city = cities.spawn(Owner.DEFENDER, (2, 2))
    assert cities.damage(city, 1000) == 100
    assert cities.view(city).active
    assert cities.active_ids() == (city,)
    assert cities.heal(city, 10) == 10
    with pytest.raises(ValueError, match="zero-HP"):
        cities.capture(city)
    assert cities.damage(city, 10) == 10
    cities.capture(city)
    assert cities.active_ids() == ()
    assert not cities.view(city).active
    assert cities.spawn(Owner.DEFENDER, (3, 3)) == 1
    with pytest.raises(ValueError, match="captured"):
        cities.heal(city, 1)


def test_entity_views_and_copies_do_not_alias_arrays() -> None:
    units = UnitStates()
    cities = CityStates()
    unit = units.spawn(Owner.ATTACKER, UnitKind.WARRIOR, (0, 0))
    city = cities.spawn(Owner.DEFENDER, (2, 2))
    unit_view, city_view = units.view(unit), cities.view(city)
    unit_copy, city_copy = units.copy(), cities.copy()
    unit_copy.damage(unit, 9)
    city_copy.damage(city, 8)
    assert units.view(unit) == unit_view
    assert cities.view(city) == city_view
    assert units.snapshot() == (unit_view,)
    assert cities.snapshot() == (city_view,)
    with pytest.raises(FrozenInstanceError):
        unit_view.hp = 5  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        city_view.hp = 5  # type: ignore[misc]


@pytest.mark.parametrize("amount", [-1, 1.5, True])
def test_invalid_damage_is_rejected_without_change(amount: object) -> None:
    units = UnitStates()
    unit = units.spawn(Owner.ATTACKER, UnitKind.WARRIOR, (0, 0))
    before = units.snapshot()
    with pytest.raises(ValueError, match="damage"):
        units.damage(unit, amount)  # type: ignore[arg-type]
    assert units.snapshot() == before


def test_invalid_spawn_and_unknown_lookup() -> None:
    units = UnitStates()
    cities = CityStates()
    with pytest.raises(ValueError, match="owner"):
        units.spawn(7, UnitKind.WARRIOR, (0, 0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="position"):
        cities.spawn(Owner.DEFENDER, (-1, 0))
    with pytest.raises(ValueError, match="unknown"):
        units.view(0)
    assert (units.count, cities.count) == (0, 0)
