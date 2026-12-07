"""Frozen benchmark and golden scripted episode regressions."""

import json
from dataclasses import asdict, astuple, replace
from enum import Enum
from pathlib import Path

import pytest

from engine.actions import CaptureEvent, DamageEvent, HealEvent, Move, RangedAttack
from engine.game import Game
from engine.scenarios import (
    InitialSiegeScenario,
    archer_los_mechanics_scenario,
    make_initial_siege,
    river_terrain_mechanics_scenario,
)
from engine.traces import (
    INITIAL_TIMEOUT_TRACE,
    INITIAL_VICTORY_TRACE,
    MELEE_ONLY_DEFEAT_TRACE,
    SCRIPTED_TRACES,
    ScriptedTrace,
    play_trace,
)
from engine.types import Feature, Outcome, TargetKind, Terrain, UnitKind

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "golden_traces_v1.json"


def jsonable(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    return value


def summarize_trace(trace: ScriptedTrace, seed: int = 7) -> dict:
    game = play_trace(trace, seed=seed)
    snap = game.snapshot()
    return {
        "scenario": trace.scenario.name,
        "version": trace.scenario.version,
        "seed": seed,
        "actions": [
            [action.kind.value, *jsonable(astuple(action))] for action in game.actions
        ],
        "events": [
            [event.kind.value, *jsonable(astuple(event))] for event in game.events
        ],
        "final": {
            "turn": snap.turn,
            "turn_limit": snap.turn_limit,
            "outcome": None if snap.outcome is None else snap.outcome.value,
            # The v1 golden schema predates optional fortification state.
            "units": [
                {
                    key: value
                    for key, value in jsonable(asdict(unit)).items()
                    if key != "fortified"
                }
                for unit in snap.units
            ],
            "cities": [jsonable(asdict(city)) for city in snap.cities],
        },
    }


def test_initial_benchmark_is_exact_and_seeded_reset_is_reproducible() -> None:
    spec = InitialSiegeScenario()
    assert (spec.name, spec.version, spec.width, spec.height, spec.turn_limit) == (
        "initial-siege",
        1,
        6,
        6,
        20,
    )
    assert [(unit.kind, unit.position) for unit in spec.units] == [
        (UnitKind.WARRIOR, (3, 1)),
        (UnitKind.WARRIOR, (4, 2)),
        (UnitKind.SLINGER, (2, 2)),
    ]
    assert spec.cities[0].position == (3, 3)
    assert spec.rivers == ()
    assert all(tile == Terrain.PLAINS for row in spec.terrain for tile in row)
    assert all(tile == Feature.NONE for row in spec.features for tile in row)
    game = make_initial_siege(seed=19)
    assert game.snapshot() == make_initial_siege(seed=19).snapshot()
    game.end_turn()
    assert game.reset() == make_initial_siege(seed=19).snapshot()


def test_victory_trace_exercises_healing_ranged_zero_and_melee_capture() -> None:
    game = play_trace(INITIAL_VICTORY_TRACE)
    assert game.state.outcome == Outcome.CITY_CAPTURED
    assert game.state.turn == 3
    assert [unit.hp for unit in game.state.units.snapshot()] == [36, 36, 80]
    assert game.state.units.view(1).position == (3, 3)
    assert any(
        isinstance(event, HealEvent) and event.target_kind == TargetKind.UNIT
        for event in game.events
    )
    assert any(
        isinstance(event, HealEvent) and event.target_kind == TargetKind.CITY
        for event in game.events
    )
    zero_by_ranged = [
        event
        for event in game.events
        if isinstance(event, DamageEvent)
        and event.target_kind == TargetKind.CITY
        and event.hp_after == 0
        and isinstance(game.actions[event.action_id], RangedAttack)
    ]
    assert len(zero_by_ranged) == 1
    assert isinstance(game.events[-2], CaptureEvent)
    assert game.state.cities.view(0).active is False
    game.state.validate()


def test_named_defeat_and_timeout_traces_have_distinct_scenario_identity() -> None:
    defeat = play_trace(MELEE_ONLY_DEFEAT_TRACE)
    timeout = play_trace(INITIAL_TIMEOUT_TRACE)
    assert MELEE_ONLY_DEFEAT_TRACE.scenario.name == "melee-only-defeat"
    assert all(
        unit.kind == UnitKind.WARRIOR for unit in MELEE_ONLY_DEFEAT_TRACE.scenario.units
    )
    assert defeat.state.outcome == Outcome.ATTACKERS_DESTROYED
    assert defeat.state.cities.view(0).hp == 45
    assert timeout.scenario.name == "initial-siege"
    assert timeout.state.outcome == Outcome.TURN_LIMIT
    assert timeout.state.turn == 20
    assert len(timeout.actions) == 20


def test_named_river_terrain_fixture_exercises_geometry() -> None:
    game = Game(river_terrain_mechanics_scenario())
    assert game.scenario.name == "river-terrain-mechanics"
    assert game.state.map.movement_cost((2, 0)) == 2  # Woods.
    assert game.state.map.movement_cost((1, 1)) == 2  # Hills.
    assert game.state.map.movement_cost((1, 2)) is None  # Mountain.
    assert game.state.map.movement_cost((4, 4)) is None  # Ocean.
    event = game.apply(Move(0, (2, 0)))[0]
    assert (event.cost, event.movement_before, event.movement_after) == (4, 2, 0)


def test_named_archer_fixture_has_alternate_clear_range_two_path() -> None:
    scenario = archer_los_mechanics_scenario()
    game = Game(scenario)
    assert game.scenario.name == "archer-los-mechanics"
    shot = RangedAttack(0, TargetKind.CITY, 0)
    assert shot in game.legal_actions()
    terrain = [list(row) for row in scenario.terrain]
    terrain[1][2] = int(Terrain.MOUNTAINS)
    blocked = replace(scenario, terrain=tuple(tuple(row) for row in terrain))
    assert shot not in Game(blocked).legal_actions()


@pytest.mark.parametrize("trace", SCRIPTED_TRACES, ids=lambda trace: trace.name)
def test_golden_action_event_and_final_state_summary(trace: ScriptedTrace) -> None:
    golden = json.loads(GOLDEN_PATH.read_text())
    assert golden["schema_version"] == 1
    assert summarize_trace(trace) == golden["traces"][trace.name]


def test_replaying_named_traces_with_same_seed_is_exact() -> None:
    for trace in SCRIPTED_TRACES:
        first, second = play_trace(trace, 7), play_trace(trace, 7)
        assert first.snapshot() == second.snapshot()
        assert first.actions == second.actions
        assert first.events == second.events
