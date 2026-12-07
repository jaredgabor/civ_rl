"""Headless script runner: python -m debug.cli --trace initial-victory."""

import argparse
import json
from pathlib import Path

from debug.formatting import (
    format_action,
    format_event,
    format_rejection,
    format_snapshot,
)
from engine.actions import (
    Action,
    EndTurn,
    IllegalAction,
    MeleeAttack,
    Move,
    RangedAttack,
)
from engine.game import Game
from engine.scenarios import InitialSiegeScenario, melee_only_defeat_scenario
from engine.traces import SCRIPTED_TRACES, ScriptedTrace
from engine.types import Owner, TargetKind


def _decode_action(record: object) -> Action:
    if not isinstance(record, dict):
        raise ValueError("each action must be an object")
    kind = record.get("kind")
    if kind == "move":
        destination = record.get("destination")
        if (
            not isinstance(destination, list)
            or len(destination) != 2
            or any(type(value) is not int for value in destination)
        ):
            raise ValueError("move destination must be a two-integer array")
        return Move(record.get("unit_id"), tuple(destination))
    if kind in ("melee_attack", "ranged_attack"):
        target_kind = TargetKind(record.get("target_kind"))
        action_type = MeleeAttack if kind == "melee_attack" else RangedAttack
        return action_type(record.get("unit_id"), target_kind, record.get("target_id"))
    if kind == "end_turn":
        return EndTurn(Owner(record.get("owner", Owner.ATTACKER)))
    raise ValueError(f"unknown action kind: {kind}")


def _load_actions(path: Path) -> tuple[Action, ...]:
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise ValueError("action trace file must contain a JSON array")
    return tuple(_decode_action(record) for record in data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Print a deterministic Civ-RL action trace"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--trace",
        choices=[trace.name for trace in SCRIPTED_TRACES],
        default="initial-victory",
        help="named built-in trace (default: initial-victory)",
    )
    source.add_argument(
        "--actions", type=Path, help="JSON array of typed action objects"
    )
    parser.add_argument(
        "--scenario",
        choices=("initial-siege", "melee-only-defeat"),
        default="initial-siege",
        help="scenario for --actions",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    try:
        if args.actions is None:
            trace: ScriptedTrace = next(
                trace for trace in SCRIPTED_TRACES if trace.name == args.trace
            )
            scenario, actions = trace.scenario, trace.actions
            label = trace.name
        else:
            scenario = (
                InitialSiegeScenario()
                if args.scenario == "initial-siege"
                else melee_only_defeat_scenario()
            )
            actions = _load_actions(args.actions)
            label = str(args.actions)
        game = Game(scenario, seed=args.seed)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Setup error: {error}")
        return 2

    print(
        f"Trace {label} | scenario {scenario.name} v{scenario.version} | seed {args.seed}"
    )
    print(format_snapshot(game.snapshot()))
    for index, action in enumerate(actions):
        print(f"Action {index}: {format_action(action)}")
        try:
            events = game.apply(action)
        except IllegalAction as error:
            print(format_rejection(error))
            return 2
        for event in events:
            print("  " + format_event(event))
        print(format_snapshot(game.snapshot()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
