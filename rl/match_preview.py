"""Write review-only PNG openings and short script-vs-script match replays."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from engine.game import Game
from engine.types import Owner
from render.debug_renderer import DebugRenderer
from replay.codec import canonical_json, encode_action, encode_snapshot
from rl.match_env import replay_match_actions
from rl.match_scenarios import (
    DEFAULT_BANK,
    GeneratorConfig,
    encode_case,
    load_validation_bank,
)
from rl.match_scripts import ScriptedMatchOpponent, ScriptStyle


def write_previews(bank: Path, output: Path, *, max_actions: int = 1000) -> dict:
    """One opening per family; three action frames and one final frame per replay."""
    if output.exists():
        raise FileExistsError(output)
    _, cases = load_validation_bank(bank, GeneratorConfig.load())
    output.mkdir(parents=True)
    renderer = DebugRenderer()
    examples = []
    for family in dict.fromkeys(case.family for case in cases):
        case = next(case for case in cases if case.family == family)
        directory = output / family
        directory.mkdir()
        game = Game(case.spec, seed=case.seed)
        renderer.save_png(game.snapshot(), directory / "opening.png")
        scripts = {
            Owner.ATTACKER: ScriptedMatchOpponent(case.seed, ScriptStyle.AGGRESSIVE),
            Owner.DEFENDER: ScriptedMatchOpponent(case.seed + 1, ScriptStyle.OBJECTIVE),
        }
        for _ in range(max_actions):
            if game.result is not None:
                break
            action = scripts[game.state.active_owner].choose_action(game)
            events = game.apply(action)
            if len(game.actions) <= 3:
                renderer.save_png(
                    game.snapshot(),
                    directory / f"action-{len(game.actions):03d}.png",
                    last_action=action,
                    events=events,
                )
        else:
            if game.result is None:
                game.terminate_action_limit()
        renderer.save_png(game.snapshot(), directory / "final.png")
        replay = replay_match_actions(
            case.spec, case.seed, game.actions, action_limit=max_actions
        )
        if replay.snapshot() != game.snapshot() or replay.events != game.events:
            raise RuntimeError("scripted preview does not replay identically")
        trace = {
            "version": 1,
            "case": encode_case(case),
            "engine_seed": game.seed,
            "script_by_owner": {
                str(int(owner)): script.label for owner, script in scripts.items()
            },
            "actions": [encode_action(action) for action in game.actions],
            "final_snapshot": encode_snapshot(game.snapshot()),
            "result": {
                "winner": None
                if game.result.winner is None
                else int(game.result.winner),
                "reason": game.result.reason.value,
                "round": game.result.round,
            },
        }
        trace["digest"] = hashlib.sha256(canonical_json(trace).encode()).hexdigest()
        (directory / "replay.json").write_text(json.dumps(trace, indent=2) + "\n")
        examples.append(
            {
                "family": family,
                "case_id": case.case_id,
                "actions": len(game.actions),
                "result": trace["result"],
                "path": str(directory),
            }
        )
    summary = {"version": 1, "bank": str(bank), "examples": examples}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(write_previews(args.bank, args.output), indent=2))


if __name__ == "__main__":
    main()
