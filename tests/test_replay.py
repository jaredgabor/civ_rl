"""Self-contained replay round trips, tamper detection, seeking, and CLI."""

import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace

import pytest

from engine.actions import Move
from engine.game import Game
from engine.rules import STANDARD_RULES
from engine.scenarios import CityPlacement, ScenarioSpec, UnitPlacement
from engine.traces import SCRIPTED_TRACES, play_trace
from engine.types import Outcome, Owner, UnitKind
from replay.codec import encode_scenario
from replay.record import (
    ReplayMismatch,
    ReplayPlayer,
    ReplayRecord,
    load_record,
    record_game,
    truth_digest,
)


@pytest.mark.parametrize("trace", SCRIPTED_TRACES, ids=lambda trace: trace.name)
def test_complete_replay_survives_json_and_fresh_process(trace, tmp_path) -> None:
    original = play_trace(trace, seed=7)
    saved = record_game(original)
    path = tmp_path / f"{trace.name}.json"
    saved.save(path)
    loaded = load_record(path)
    replayed = loaded.verify()
    assert loaded.to_dict() == json.loads(path.read_text())
    assert replayed.events == original.events
    assert replayed.snapshot() == original.snapshot()
    assert replayed.state.outcome == original.state.outcome
    assert loaded.scenario.name == trace.scenario.name
    if original.state.outcome == Outcome.ATTACKERS_DESTROYED:
        assert loaded.scenario.name == "melee-only-defeat"
        assert [unit.kind for unit in loaded.scenario.units] == [UnitKind.WARRIOR]

    completed = subprocess.run(
        [sys.executable, "-m", "replay.cli", "--input", str(path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert f"scenario {trace.scenario.name}" in completed.stdout
    assert f"status {original.state.outcome.value}" in completed.stdout
    assert f"Action {len(trace.actions) - 1}:" in completed.stdout


def test_complete_scenario_and_custom_rules_survive_round_trip() -> None:
    scenario = ScenarioSpec(
        name="custom-river",
        version=3,
        width=3,
        height=3,
        units=(UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (0, 0)),),
        cities=(CityPlacement(Owner.DEFENDER, (2, 2)),),
        terrain=((2, 2, 2), (2, 3, 2), (2, 2, 2)),
        features=((0, 0, 0), (0, 1, 0), (0, 0, 0)),
        rivers=(((0, 0), (0, 1)),),
        turn_limit=9,
        rules=replace(STANDARD_RULES, city_max_hp=120, city_heal=7),
    )
    game = Game(scenario, seed=13)
    game.apply(Move(0, (0, 1)))
    record = record_game(game)
    decoded = ReplayRecord.from_dict(json.loads(json.dumps(record.to_dict())))
    assert decoded.scenario == scenario
    assert decoded.verify().snapshot() == game.snapshot()
    assert decoded.outcome is None  # Nonterminal prefixes can also be inspected.
    assert encode_scenario(decoded.scenario)["terrain"] == [
        list(row) for row in scenario.terrain
    ]


def test_step_and_seek_reconstruct_exact_frames() -> None:
    record = record_game(play_trace(SCRIPTED_TRACES[0], seed=11))
    player = ReplayPlayer(record)
    assert player.frame().index == 0
    assert player.frame().action is None
    first = player.step()
    assert first.index == 1
    assert first.action == record.actions[0]
    assert first.events == tuple(
        event for event in record.events if event.action_id == 0
    )
    assert first.snapshot.units[0].position == (3, 2)
    assert player.seek(0).snapshot == Game(record.scenario, seed=11).snapshot()
    assert player.seek(1) == first
    assert player.seek(len(record.actions)).snapshot == record.final_snapshot
    with pytest.raises(IndexError, match="final"):
        player.step()
    with pytest.raises(IndexError, match="index"):
        player.seek(-1)
    with pytest.raises(IndexError, match="index"):
        player.seek(len(record.actions) + 1)


def test_schema_rules_and_malformed_fields_are_rejected(tmp_path) -> None:
    good = record_game(play_trace(SCRIPTED_TRACES[0])).to_dict()
    changes = [
        ({"schema_version": 2}, "unsupported replay schema"),
        ({"ruleset_version": 2}, "unsupported ruleset"),
        ({"seed": True}, "seed must be an integer"),
        (
            {"actions": [{"kind": "move", "unit_id": 0, "destination": [0]}]},
            "destination",
        ),
    ]
    for patch, message in changes:
        bad = deepcopy(good)
        bad.update(patch)
        with pytest.raises(ValueError, match=message):
            ReplayRecord.from_dict(bad)
    bad = deepcopy(good)
    del bad["scenario"]["terrain"]
    with pytest.raises(ValueError, match="scenario fields"):
        ReplayRecord.from_dict(bad)
    bad = deepcopy(good)
    bad["scenario"]["units"][0]["owner"] = 99
    with pytest.raises(ValueError, match="unit owner"):
        ReplayRecord.from_dict(bad)
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"schema_version":1,"schema_version":1}')
    with pytest.raises(ValueError, match="duplicate JSON field"):
        load_record(duplicate)


def test_digest_event_action_and_final_state_mismatches_are_explained(tmp_path) -> None:
    good = record_game(play_trace(SCRIPTED_TRACES[0]))

    corrupted = deepcopy(good.to_dict())
    corrupted["events"][0]["cost"] = 99
    with pytest.raises(ReplayMismatch, match="digest mismatch"):
        ReplayRecord.from_dict(corrupted).verify()

    changed_events = ReplayRecord.from_dict(corrupted)
    changed_events = replace(
        changed_events,
        digest=truth_digest(changed_events.events, changed_events.final_snapshot),
    )
    with pytest.raises(ReplayMismatch, match="action 0 events differ"):
        changed_events.verify()

    changed_action = deepcopy(good.to_dict())
    changed_action["actions"][0]["destination"] = [0, 0]
    with pytest.raises(ReplayMismatch, match="action 0 is illegal"):
        ReplayRecord.from_dict(changed_action).verify()

    changed_final = deepcopy(good.to_dict())
    changed_final["final_snapshot"]["units"][0]["hp"] = 35
    changed_final = ReplayRecord.from_dict(changed_final)
    changed_final = replace(
        changed_final,
        digest=truth_digest(changed_final.events, changed_final.final_snapshot),
    )
    with pytest.raises(ReplayMismatch, match="final snapshot differs"):
        changed_final.verify()

    changed_outcome = replace(good, outcome=Outcome.TURN_LIMIT)
    with pytest.raises(ReplayMismatch, match="record outcome"):
        changed_outcome.verify()

    path = tmp_path / "bad.json"
    changed_events.save(path)
    with pytest.raises(ReplayMismatch, match="events differ"):
        load_record(path)


def test_cli_writes_requested_record_and_png_frames_only(tmp_path) -> None:
    record_path = tmp_path / "victory.json"
    opening = tmp_path / "opening.png"
    ending = tmp_path / "ending.png"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "replay.cli",
            "--trace",
            "initial-victory",
            "--save-record",
            str(record_path),
            "--frame",
            f"0:{opening}",
            "--frame",
            f"12:{ending}",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert load_record(record_path).outcome == Outcome.CITY_CAPTURED
    assert opening.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert ending.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "ending.png",
        "opening.png",
        "victory.json",
    ]


def test_benchmark_counts_actions_without_rendering() -> None:
    from replay.benchmark import measure

    steps, elapsed = measure(episodes=2)
    assert steps == 2 * len(SCRIPTED_TRACES[0].actions)
    assert elapsed > 0
    with pytest.raises(ValueError, match="positive"):
        measure(episodes=0)
