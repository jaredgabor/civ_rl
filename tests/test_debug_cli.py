"""Text diagnostics and headless trace command tests."""

import json

from debug.cli import main
from debug.formatting import (
    format_action,
    format_event,
    format_rejection,
    format_snapshot,
)
from engine.actions import IllegalAction, MeleeAttack, Move
from engine.scenarios import make_initial_siege
from engine.traces import INITIAL_VICTORY_TRACE, play_trace
from engine.types import Owner, TargetKind


def test_snapshot_formatter_is_read_only_and_complete() -> None:
    game = make_initial_siege(seed=3)
    before = game.snapshot()
    output = format_snapshot(before)
    assert "Turn 1/20 | active attacker | status ongoing" in output
    assert "City 0 defender (3,3) HP 100/100 active" in output
    assert "Unit 0 attacker warrior (3,1) HP 100/100 MP 2 alive" in output
    assert "Unit 2 attacker slinger (2,2) HP 80/80 MP 2 alive" in output
    assert game.snapshot() == before


def test_action_event_rejection_and_terminal_formatting_are_pure() -> None:
    game = make_initial_siege()
    action = Move(0, (3, 2))
    before = game.snapshot()
    assert format_action(action) == "Move unit 0 to (3,2)"
    assert format_rejection(IllegalAction(action, "not_legal", "blocked")) == (
        "Rejected Move unit 0 to (3,2): not_legal — blocked"
    )
    assert game.snapshot() == before
    event = game.apply(action)[0]
    assert format_event(event) == "[0] unit 0 moved (3,1) -> (3,2) (cost 1, MP 2->1)"
    assert format_action(MeleeAttack(0, TargetKind.CITY, 0)) == "Melee unit 0 -> city 0"
    victory = play_trace(INITIAL_VICTORY_TRACE)
    assert "status city_captured" in format_snapshot(victory.snapshot())
    assert format_event(victory.events[-1]) == "[11] episode ended: city_captured"


def test_named_victory_cli_prints_every_transition(capsys) -> None:
    assert main(["--trace", "initial-victory", "--seed", "7"]) == 0
    output = capsys.readouterr().out
    assert "Trace initial-victory | scenario initial-siege v1 | seed 7" in output
    assert output.count("Action ") == len(INITIAL_VICTORY_TRACE.actions)
    assert "city 0 took 5 damage (HP 5->0)" in output
    assert "unit 1 captured city 0 at (3,3)" in output
    assert "episode ended: city_captured" in output
    assert "Turn 3/20 | active attacker | status city_captured" in output


def test_supplied_json_action_trace_and_rejected_action(tmp_path, capsys) -> None:
    path = tmp_path / "actions.json"
    path.write_text(
        json.dumps(
            [
                {"kind": "move", "unit_id": 0, "destination": [3, 2]},
                {"kind": "end_turn", "owner": int(Owner.ATTACKER)},
            ]
        )
    )
    assert main(["--actions", str(path), "--scenario", "initial-siege"]) == 0
    output = capsys.readouterr().out
    assert "Action 0: Move unit 0 to (3,2)" in output
    assert "turn 1 ended; next 2" in output
    path.write_text(
        json.dumps([{"kind": "move", "unit_id": 99, "destination": [3, 2]}])
    )
    assert main(["--actions", str(path)]) == 2
    assert "Rejected Move unit 99" in capsys.readouterr().out


def test_malformed_trace_returns_setup_error(tmp_path, capsys) -> None:
    path = tmp_path / "bad.json"
    path.write_text("not-json")
    assert main(["--actions", str(path)]) == 2
    assert "Setup error:" in capsys.readouterr().out
