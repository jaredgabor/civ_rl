"""End-to-end action gateway, healing, terminal, and reset tests."""

from dataclasses import replace

import pytest

from engine.actions import (
    CaptureEvent,
    DamageEvent,
    EndTurn,
    HealEvent,
    IllegalAction,
    MeleeAttack,
    Move,
    TerminalEvent,
    TurnEvent,
)
from engine.game import Game
from engine.rules import STANDARD_RULES
from engine.scenarios import (
    CityPlacement,
    ScenarioSpec,
    UnitPlacement,
    make_initial_siege,
)
from engine.types import Outcome, Owner, TargetKind, UnitKind


def tiny_spec(
    *, city_hp: int = 100, turn_limit: int = 20, slinger: bool = True
) -> ScenarioSpec:
    units = [UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (1, 0))]
    if slinger:
        units.append(UnitPlacement(Owner.ATTACKER, UnitKind.SLINGER, (0, 0)))
    return ScenarioSpec(
        name="tiny-siege",
        version=1,
        width=3,
        height=3,
        units=tuple(units),
        cities=(CityPlacement(Owner.DEFENDER, (1, 1)),),
        turn_limit=turn_limit,
        rules=replace(STANDARD_RULES, city_max_hp=city_hp),
    )


def test_reset_rebuilds_exact_state_and_clears_history() -> None:
    game = Game(tiny_spec(), seed=91)
    initial = game.snapshot()
    assert initial == Game(tiny_spec(), seed=91).snapshot()
    game.apply(Move(0, (0, 1)))
    assert game.actions and game.events
    assert game.reset() == initial
    assert game.actions == game.events == ()
    assert game.reset(seed=11) == Game(tiny_spec(), seed=11).snapshot()


@pytest.mark.parametrize(
    "change",
    [
        {"name": ""},
        {"version": 0},
        {"turn_limit": 0},
        {"units": ()},
        {"cities": (CityPlacement(Owner.ATTACKER, (1, 1)),)},
        {"cities": (CityPlacement(Owner.DEFENDER, (1, 1)),) * 2},
        {"units": (UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (1, 1)),)},
    ],
)
def test_scenario_validation_rejects_bad_setups(change: dict) -> None:
    with pytest.raises(ValueError):
        replace(tiny_spec(), **change)


def test_apply_move_then_attack_and_turn_flags() -> None:
    game = Game(tiny_spec())
    move_events = game.apply(Move(0, (0, 1)))
    assert move_events[0].action_id == 0
    assert game.state.units.view(0).movement_remaining == 1
    attack = MeleeAttack(0, TargetKind.CITY, 0)
    assert attack in game.legal_actions()
    attack_events = game.apply(attack)
    assert attack_events[0] == DamageEvent(1, TargetKind.CITY, 0, 25, 100, 75)
    assert game.state.units.view(0).movement_remaining == 0
    assert game.state.units.view(0).attacked
    assert game.actions == (Move(0, (0, 1)), attack)
    assert game.state.last_event == attack_events[-1]
    with pytest.raises(IllegalAction):
        game.apply(attack)
    game.state.validate()


def test_units_can_interleave_moves_within_one_turn() -> None:
    game = make_initial_siege()
    first = Move(0, (3, 0))
    other = Move(2, (1, 2))
    second = Move(0, (2, 0))

    assert first in game.legal_actions()
    game.apply(first)
    assert game.state.units.view(0).movement_remaining == 1
    assert other in game.legal_actions()
    assert second in game.legal_actions()

    game.apply(other)
    assert game.state.units.view(2).movement_remaining == 1
    assert second in game.legal_actions()

    game.apply(second)
    assert game.state.units.view(0).movement_remaining == 0
    assert game.state.units.view(0).position == (2, 0)
    assert game.state.units.view(2).position == (1, 2)
    assert game.state.turn == 1
    assert game.actions == (first, other, second)
    assert any(getattr(action, "unit_id", None) == 2 for action in game.legal_actions())
    game.state.validate()


def test_end_turn_heals_only_idle_survivors_then_city_and_resets() -> None:
    game = Game(tiny_spec())
    game.state.units.damage(0, 20)
    game.state.units.damage(1, 20)
    game.state.cities.damage(0, 15)
    game.apply(Move(0, (0, 1)))
    events = game.end_turn()
    assert events == (
        HealEvent(1, TargetKind.UNIT, 1, 10, 60, 70),
        HealEvent(1, TargetKind.CITY, 0, 10, 85, 95),
        TurnEvent(1, 1, 2),
    )
    assert game.state.units.view(0).hp == 80  # Moved: no healing.
    assert game.state.units.view(0).movement_remaining == 2
    assert not game.state.units.view(0).moved
    assert not game.state.units.view(0).attacked
    assert game.state.turn == 2
    game.state.validate()


def test_city_at_zero_can_heal_on_defender_phase() -> None:
    game = Game(tiny_spec())
    game.state.cities.damage(0, 100)
    assert game.state.cities.view(0).active
    events = game.end_turn()
    assert events[0] == HealEvent(0, TargetKind.CITY, 0, 10, 0, 10)
    assert game.state.cities.view(0).hp == 10


def test_capture_immediately_terminates_even_on_final_turn() -> None:
    game = Game(tiny_spec(city_hp=20, turn_limit=1, slinger=False))
    events = game.apply(MeleeAttack(0, TargetKind.CITY, 0))
    assert isinstance(events[-2], CaptureEvent)
    assert events[-1] == TerminalEvent(0, Outcome.CITY_CAPTURED)
    assert game.state.outcome == Outcome.CITY_CAPTURED
    assert game.state.turn == 1
    assert game.legal_actions() == ()
    assert not any(isinstance(event, HealEvent) for event in game.events)
    game.state.validate()
    before = (game.snapshot(), game.actions, game.events)
    with pytest.raises(IllegalAction, match="terminal"):
        game.end_turn()
    assert (game.snapshot(), game.actions, game.events) == before


def test_melee_only_fixture_ends_when_all_attackers_die() -> None:
    game = Game(tiny_spec(slinger=False))
    attack = MeleeAttack(0, TargetKind.CITY, 0)
    game.apply(attack)
    game.end_turn()
    game.apply(attack)
    game.end_turn()
    events = game.apply(attack)
    assert events[-1] == TerminalEvent(4, Outcome.ATTACKERS_DESTROYED)
    assert game.state.outcome == Outcome.ATTACKERS_DESTROYED
    assert game.state.cities.view(0).active
    assert game.legal_actions() == ()
    game.state.validate()


def test_twenty_turns_timeout_after_healing_without_starting_turn_21() -> None:
    game = Game(tiny_spec())
    for _ in range(19):
        game.end_turn()
    assert game.state.turn == 20
    assert game.state.outcome is None
    events = game.end_turn()
    assert events == (
        TurnEvent(19, 20, None),
        TerminalEvent(19, Outcome.TURN_LIMIT),
    )
    assert game.state.turn == 20
    assert game.state.outcome == Outcome.TURN_LIMIT
    assert game.legal_actions() == ()
    game.state.validate()


def test_final_turn_healing_precedes_timeout() -> None:
    game = Game(tiny_spec(turn_limit=1))
    game.state.units.damage(0, 15)
    game.state.cities.damage(0, 15)
    assert game.end_turn() == (
        HealEvent(0, TargetKind.UNIT, 0, 10, 85, 95),
        HealEvent(0, TargetKind.CITY, 0, 10, 85, 95),
        TurnEvent(0, 1, None),
        TerminalEvent(0, Outcome.TURN_LIMIT),
    )
    assert game.state.turn == 1


def test_rejected_action_never_changes_state_rng_or_histories() -> None:
    game = Game(tiny_spec())
    before = (game.snapshot(), game.actions, game.events)
    for action in (Move(99, (0, 1)), EndTurn(Owner.DEFENDER), object()):
        with pytest.raises(IllegalAction):
            game.apply(action)  # type: ignore[arg-type]
        assert (game.snapshot(), game.actions, game.events) == before
    game.apply(MeleeAttack(0, TargetKind.CITY, 0))
    before = (game.snapshot(), game.actions, game.events)
    with pytest.raises(IllegalAction):
        game.apply(MeleeAttack(0, TargetKind.CITY, 0))
    assert (game.snapshot(), game.actions, game.events) == before


def test_same_seed_and_trace_yield_identical_snapshots_and_events() -> None:
    trace = (
        MeleeAttack(0, TargetKind.CITY, 0),
        EndTurn(Owner.ATTACKER),
        MeleeAttack(0, TargetKind.CITY, 0),
    )
    games = [Game(tiny_spec(), seed=123) for _ in range(2)]
    for game in games:
        for action in trace:
            game.apply(action)
    assert games[0].snapshot() == games[1].snapshot()
    assert games[0].events == games[1].events
    assert games[0].actions == games[1].actions
