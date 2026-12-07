"""Replay sampled cross-seed payoff draws with one PNG per engine action."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
from pathlib import Path

import torch

from debug.formatting import format_action, format_event, format_snapshot
from engine.game import Game
from engine.types import Owner
from render.debug_renderer import DebugRenderer
from replay.codec import encode_action, encode_snapshot
from rl.match_env import MatchCivEnv, replay_match_actions
from rl.match_payoff import _seed
from rl.match_pool import FrozenPolicyOpponent, OpponentPool
from rl.match_scenarios import (
    DEFAULT_CONFIG,
    GeneratorConfig,
    encode_case,
    load_validation_bank,
    paired_spec,
)


def _choose(rows: list[dict], count: int, sample_seed: int) -> list[dict]:
    eligible = [
        row
        for row in rows
        if row["policy_a"] != row["policy_b"] and row["result"] == "draw"
    ]
    if count < 1 or count > len(eligible):
        raise ValueError("draw count is outside the cross-seed payoff rows")
    rng = random.Random(sample_seed)
    selected = []
    # Cover each case and both policy directions before filling random slots.
    for case_id in sorted({row["case_id"] for row in eligible}):
        for a, b in (("seed0", "seed1"), ("seed1", "seed0")):
            group = [
                row
                for row in eligible
                if row["case_id"] == case_id
                and (row["policy_a"], row["policy_b"]) == (a, b)
            ]
            if group and len(selected) < count:
                selected.append(rng.choice(group))
    remaining = [row for row in eligible if row not in selected]
    selected.extend(rng.sample(remaining, count - len(selected)))
    rng.shuffle(selected)
    return selected


def _replay(row: dict, case, pool: OpponentPool, action_limit: int, output: Path):
    learner = pool.model(row["policy_a"])
    rival = pool.model(row["policy_b"])
    mode = row["mode"]
    owner = Owner[row["learner_owner"].upper()]
    spec = paired_spec(case, Owner[row["initiative"].upper()])
    env = MatchCivEnv(
        spec,
        learner_owner=owner,
        opponent_factory=lambda seed: FrozenPolicyOpponent(
            rival, seed, deterministic=mode == "deterministic"
        ),
        action_limit=action_limit,
    )
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(_seed(row["engine_seed"], row["policy_a"]))
            observation, _ = env.reset(seed=row["engine_seed"])
            learner_actions = 0
            while env.game.result is None:
                with torch.inference_mode():
                    index, _ = learner.predict(
                        observation,
                        deterministic=mode == "deterministic",
                        action_masks=env.action_masks(),
                    )
                observation, _, done, _, _ = env.step(int(index))
                learner_actions += 1
                if done:
                    break
        original = env.game
        result = original.result
        actual = {
            "result": "draw"
            if result.winner is None
            else "win"
            if result.winner == owner
            else "loss",
            "reason": result.reason.value,
            "round": result.round,
            "learner_actions": learner_actions,
            "engine_actions": len(original.actions),
        }
        if any(row[key] != value for key, value in actual.items()):
            raise RuntimeError(f"payoff replay differs from report: {row} vs {actual}")
        actions = original.actions
        seed = original.seed
        truth = original.snapshot()
        events = original.events
    finally:
        env.close()

    reconstructed = replay_match_actions(spec, seed, actions, action_limit=action_limit)
    if (
        reconstructed.snapshot() != truth
        or reconstructed.events != events
        or reconstructed.result != result
    ):
        raise RuntimeError("engine-only replay differs from policy episode")

    output.mkdir(parents=True, exist_ok=False)
    renderer = DebugRenderer(figsize=(9.0, 6.0), dpi=80)
    game = Game(spec, seed=seed)
    lines = [
        f"{row['policy_a']} vs {row['policy_b']} · {row['case_id']}",
        f"Mode: {mode}; learner: {row['learner_owner']}; initiative: {row['initiative']}",
        f"Result: {row['result']} ({row['reason']}) at round {row['round']}",
        f"Learner actions: {learner_actions}; engine actions: {len(actions)}",
        "",
        "Opening",
        format_snapshot(game.snapshot()),
        "",
    ]
    renderer.save_png(game.snapshot(), output / "frame-0000.png")
    sections = [
        '<section><h2>Opening</h2><img loading="lazy" src="frame-0000.png" '
        'alt="Opening position"></section>'
    ]
    for number, action in enumerate(actions, start=1):
        step_events = game.apply(action)
        if game.result is None and number >= action_limit:
            step_events = (*step_events, game.terminate_action_limit())
        title = f"Action {number}: {format_action(action)}"
        frame_name = f"frame-{number:04d}.png"
        renderer.save_png(
            game.snapshot(), output / frame_name, last_action=action, events=step_events
        )
        event_text = [format_event(event) for event in step_events]
        lines.extend([title, *event_text, format_snapshot(game.snapshot()), ""])
        sections.append(
            f"<section><h2>{html.escape(title)}</h2><p>"
            + "<br>".join(map(html.escape, event_text))
            + f'</p><img loading="lazy" src="{frame_name}" '
            + f'alt="{html.escape(title)}"></section>'
        )
    if game.snapshot() != truth or game.events != events:
        raise RuntimeError("render replay differs from policy episode")
    (output / "trajectory.txt").write_text("\n".join(lines))
    (output / "replay.json").write_text(
        json.dumps(
            {
                "payoff_row": row,
                "case": encode_case(case),
                "engine_seed": seed,
                "actions": [encode_action(action) for action in actions],
                "final_snapshot": encode_snapshot(truth),
            },
            indent=2,
        )
        + "\n"
    )
    heading = f"{row['policy_a']} vs {row['policy_b']} · {row['case_id']}"
    (output / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>"
        + html.escape(heading)
        + "</title><style>body{font:16px system-ui;max-width:960px;margin:auto}"
        + "img{max-width:100%}section{border-top:1px solid #aaa;padding:1em 0}</style>"
        + f"<h1>{html.escape(heading)}</h1><p>Draw by {html.escape(row['reason'])} "
        + f"at round {row['round']} · {mode} · learner {row['learner_owner']} "
        + f"· initiative {row['initiative']} · {len(actions)} engine actions</p>"
        + '<p><a href="trajectory.txt">Text trajectory</a> · '
        + '<a href="replay.json">Replay JSON</a></p>'
        + "".join(sections)
        + "\n"
    )
    return {"row": row, "frames": len(actions) + 1, "engine_seed": seed}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--sample-seed", type=int, default=20261026)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = json.loads(args.report.read_text())
    pool_path = Path(report["pool_manifest"])
    if (
        hashlib.sha256(pool_path.read_bytes()).hexdigest()
        != report["pool_manifest_sha256"]
    ):
        raise ValueError("pool manifest changed since payoff evaluation")
    pool = OpponentPool(pool_path)
    bank_path = Path(report["bank"])
    bank, cases = load_validation_bank(bank_path, GeneratorConfig.load(DEFAULT_CONFIG))
    if bank["digest"] != report["bank_digest"]:
        raise ValueError("validation bank changed since payoff evaluation")
    cases_by_id = {case.case_id: case for case in cases}
    selected = _choose(report["rows"], args.count, args.sample_seed)
    torch.set_num_threads(1)
    args.output.mkdir(parents=True)
    results = []
    links = []
    for number, row in enumerate(selected, start=1):
        result = _replay(
            row,
            cases_by_id[row["case_id"]],
            pool,
            report["action_limit"],
            args.output / f"match-{number:02d}",
        )
        results.append(result)
        label = (
            f"{row['case_id']} · {row['policy_a']} vs {row['policy_b']} · "
            f"{row['mode']} · learner {row['learner_owner']} · "
            f"initiative {row['initiative']} · {result['frames']} PNGs"
        )
        links.append(
            f'<li><a href="match-{number:02d}/index.html">{html.escape(label)}</a></li>'
        )
        print(f"Match {number}/{len(selected)}: {label}", flush=True)
    (args.output / "manifest.json").write_text(
        json.dumps(
            {
                "source_report": str(args.report.resolve()),
                "source_report_sha256": hashlib.sha256(
                    args.report.read_bytes()
                ).hexdigest(),
                "sample_seed": args.sample_seed,
                "matches": results,
            },
            indent=2,
        )
        + "\n"
    )
    (args.output / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Cross-seed draw replays</title>"
        "<style>body{font:16px system-ui;max-width:900px;margin:auto}li{margin:.5em}</style>"
        "<h1>Cross-seed draw replays</h1><p>Ten sampled draws from the SP08 paired "
        "payoff report. Each match includes an opening frame and one PNG after every "
        "engine action. All replay outcomes were checked against the report.</p><ul>"
        + "".join(links)
        + "</ul>\n"
    )
    print(f"Review: {args.output / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
