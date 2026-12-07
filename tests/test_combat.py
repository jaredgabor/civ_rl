"""Capped damage and simultaneous city combat tests."""

import math
from dataclasses import replace

import pytest

from engine.actions import (
    CaptureEvent,
    DamageEvent,
    DeathEvent,
    IllegalAction,
    MeleeAttack,
    Move,
    RangedAttack,
    TerminalEvent,
)
from engine.cities import CityStates
from engine.combat import compute_damage, resolve_attack, round_damage
from engine.legal import legal_actions
from engine.map import HexMap
from engine.rules import STANDARD_RULES
from engine.state import GameState
from engine.types import Feature, Outcome, Owner, TargetKind, Terrain, UnitKind
from engine.units import UnitStates


def make_state(hex_map: HexMap | None = None) -> GameState:
    units = UnitStates()
    units.spawn(Owner.ATTACKER, UnitKind.WARRIOR, (2, 1))
    units.spawn(Owner.ATTACKER, UnitKind.SLINGER, (2, 3))
    cities = CityStates()
    cities.spawn(Owner.DEFENDER, (2, 2))
    return GameState(hex_map or HexMap(6, 6), units, cities)


def test_damage_curve_symmetry_cap_and_ranged_retaliation() -> None:
    outgoing, retaliation = compute_damage(20, 25)
    assert outgoing == pytest.approx(30 * math.exp(-5 / 25))
    assert retaliation == pytest.approx(30 * math.exp(5 / 25))
    assert compute_damage(200, 0)[0] == pytest.approx(30 * math.exp(40 / 25))
    assert compute_damage(0, 200)[0] == pytest.approx(30 * math.exp(-40 / 25))
    assert compute_damage(20, 25, ranged=True)[1] == 0


@pytest.mark.parametrize("raw,expected", [(0, 0), (2.49, 2), (2.5, 3), (3.5, 4)])
def test_rounding_is_half_up(raw: float, expected: int) -> None:
    assert round_damage(raw) == expected


@pytest.mark.parametrize("raw", [-1, float("inf"), float("nan"), True])
def test_invalid_damage_is_rejected(raw: float) -> None:
    with pytest.raises(ValueError, match="damage"):
        round_damage(raw)


def test_melee_damage_retaliation_and_attack_budget() -> None:
    state = make_state()
    events = resolve_attack(state, MeleeAttack(0, TargetKind.CITY, 0), 12)
    assert events == (
        DamageEvent(12, TargetKind.CITY, 0, 25, 100, 75),
        DamageEvent(12, TargetKind.UNIT, 0, 37, 100, 63),
    )
    assert state.units.view(0).attacked
    assert state.units.view(0).movement_remaining == 0
    assert state.outcome is None
    before = state.snapshot()
    with pytest.raises(IllegalAction):
        resolve_attack(state, MeleeAttack(0, TargetKind.CITY, 0), 13)
    assert state.snapshot() == before
    state.validate()


def test_ranged_attack_can_zero_city_but_never_capture() -> None:
    state = make_state()
    state.cities.damage(0, 90)
    events = resolve_attack(state, RangedAttack(1, TargetKind.CITY, 0), 0)
    assert events == (DamageEvent(0, TargetKind.CITY, 0, 10, 10, 0),)
    assert state.cities.view(0).active
    assert state.units.view(1).hp == 80
    assert state.units.view(1).position == (2, 3)
    assert state.units.view(1).attacked
    assert state.units.view(1).movement_remaining == 0
    assert state.outcome is None
    assert Move(1, (2, 2)) not in legal_actions(state)
    state.validate()


def test_surviving_melee_captures_and_enters_city_atomically() -> None:
    state = make_state()
    state.cities.damage(0, 80)
    events = resolve_attack(state, MeleeAttack(0, TargetKind.CITY, 0), 3)
    assert events == (
        DamageEvent(3, TargetKind.CITY, 0, 20, 20, 0),
        DamageEvent(3, TargetKind.UNIT, 0, 37, 100, 63),
        CaptureEvent(3, 0, 0, (2, 2)),
        TerminalEvent(3, Outcome.CITY_CAPTURED),
    )
    assert not state.cities.view(0).active
    assert state.units.view(0).position == (2, 2)
    assert state.outcome == Outcome.CITY_CAPTURED
    assert legal_actions(state) == ()
    state.validate()


def test_simultaneous_lethal_hit_leaves_zero_hp_city_uncaptured() -> None:
    state = make_state()
    state.cities.damage(0, 80)
    state.units.damage(0, 80)
    events = resolve_attack(state, MeleeAttack(0, TargetKind.CITY, 0), 0)
    assert events == (
        DamageEvent(0, TargetKind.CITY, 0, 20, 20, 0),
        DamageEvent(0, TargetKind.UNIT, 0, 20, 20, 0),
        DeathEvent(0, 0, (2, 1)),
    )
    assert state.cities.view(0).active
    assert state.outcome is None
    assert state.unit_at((2, 1)) is None
    state.validate()


def test_preexisting_zero_hp_city_still_retaliates() -> None:
    state = make_state()
    state.cities.damage(0, 100)
    events = resolve_attack(state, MeleeAttack(0, TargetKind.CITY, 0), 0)
    assert events[0] == DamageEvent(0, TargetKind.CITY, 0, 0, 0, 0)
    assert events[1] == DamageEvent(0, TargetKind.UNIT, 0, 37, 100, 63)
    assert isinstance(events[2], CaptureEvent)
    state.validate()


def test_melee_capture_requires_unit_capture_capability() -> None:
    no_capture_warrior = replace(
        STANDARD_RULES.unit(UnitKind.WARRIOR), can_capture_city=False
    )
    rules = replace(
        STANDARD_RULES,
        unit_types=(no_capture_warrior, *STANDARD_RULES.unit_types[1:]),
    )
    units = UnitStates(rules=rules)
    units.spawn(Owner.ATTACKER, UnitKind.WARRIOR, (2, 1))
    cities = CityStates(rules=rules)
    cities.spawn(Owner.DEFENDER, (2, 2))
    cities.damage(0, 100)
    state = GameState(HexMap(6, 6), units, cities, rules=rules)
    events = resolve_attack(state, MeleeAttack(0, TargetKind.CITY, 0), 0)
    assert len(events) == 2
    assert state.cities.view(0).active
    assert state.outcome is None


def test_strength_and_damage_ignore_hp_terrain_river_and_roster() -> None:
    plain = make_state()
    varied_map = HexMap(6, 6, rivers=[((2, 1), (2, 2))])
    varied_map.set_tile((2, 1), Terrain.HILLS, Feature.WOODS)
    varied_map.set_tile((2, 2), Terrain.HILLS)
    varied = make_state(varied_map)
    varied.units.damage(0, 40)
    varied.cities.damage(0, 10)
    varied.units.spawn(Owner.ATTACKER, UnitKind.ARCHER, (5, 5))
    plain_events = resolve_attack(plain, MeleeAttack(0, TargetKind.CITY, 0), 0)
    varied_events = resolve_attack(varied, MeleeAttack(0, TargetKind.CITY, 0), 0)
    assert (
        (plain_events[0].amount, plain_events[1].amount)
        == (varied_events[0].amount, varied_events[1].amount)
        == (25, 37)
    )


def test_rejected_wrong_target_does_not_mutate() -> None:
    state = make_state()
    before = state.snapshot()
    with pytest.raises(IllegalAction):
        resolve_attack(state, MeleeAttack(0, TargetKind.UNIT, 1), 0)
    assert state.snapshot() == before
