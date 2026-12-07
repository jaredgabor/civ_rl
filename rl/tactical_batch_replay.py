"""Render paired tactical validation replays from final curriculum checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
from pathlib import Path

import numpy as np

from debug.formatting import format_action, format_event, format_snapshot
from engine.scripted_defender import DefenderPolicy
from replay.record import ReplayPlayer, record_game
from rl.baselines import ModelPolicy, cpu_threads, preserve_random_state, seed_sampling
from rl.config import EVALUATION_ACTION_LIMIT, AgentConfig
from rl.tactical_evaluate import load_entity_checkpoint
from rl.tactical_scenarios import TacticalEnv, TacticalSuite


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source(stage: Path, suite: TacticalSuite) -> tuple[Path, AgentConfig, dict]:
    manifest = json.loads((stage / "manifest.json").read_text())
    latest = manifest["history"][-1]
    checkpoint = stage / "checkpoints" / "latest.zip"
    report = json.loads(Path(latest["report"]).read_text())
    identity = _sha(checkpoint)
    if (
        manifest["suite_digest"] != suite.digest
        or latest["step"] != manifest["latest_checkpoint_step"]
        or report["step"] != latest["step"]
        or identity != manifest["latest_checkpoint_sha256"]
        or identity != report["checkpoint_sha256"]
        or report["reports"]["concentrate_defender"]["checkpoint_sha256"] != identity
    ):
        raise ValueError(f"checkpoint, suite, and final report differ: {stage}")
    return checkpoint, AgentConfig.from_dict(manifest["config"]), report


def _replay(
    policy: ModelPolicy,
    suite: TacticalSuite,
    row: dict,
    destination: Path,
    *,
    defender_policy_override: DefenderPolicy | None = None,
) -> dict:
    env = TacticalEnv(
        suite,
        split="validation",
        tactic="concentrate_defender",
        defender_policy_override=defender_policy_override,
        config=policy.config,
    )
    try:
        with preserve_random_state(), cpu_threads(policy.config.torch_threads):
            seed_sampling(row["sampling_seed"])
            rng = np.random.default_rng(row["sampling_seed"])
            observation, _ = env.reset(options={"case_id": row["case_id"]})
            for step in range(EVALUATION_ACTION_LIMIT):
                mask = env.action_masks()
                selected = int(
                    policy.choose(
                        {key: value.copy() for key, value in observation.items()},
                        mask.copy(),
                        step=step,
                        deterministic=row["deterministic"],
                        rng=rng,
                    )
                )
                if not 0 <= selected < len(mask) or not mask[selected]:
                    raise RuntimeError("policy selected an illegal tactical action")
                observation, _, terminated, truncated, info = env.step(selected)
                if truncated or info["invalid_action"]:
                    raise RuntimeError("tactical replay produced an invalid step")
                if terminated:
                    break
            else:
                raise RuntimeError("tactical replay exceeded the action limit")
        for key, actual in (
            ("outcome", info["outcome"]),
            ("turn", info["turn"]),
            ("action_count", info["attacker_decision_count"]),
            ("city_hp", info["city_hp"]),
            ("alive_attackers", info["alive_attackers"]),
            ("alive_defenders", info["alive_defenders"]),
        ):
            if row[key] != actual:
                raise RuntimeError(
                    f"{row['case_id']} replay differs from report: "
                    f"{key} expected {row[key]}, got {actual}"
                )
        record = record_game(env.game)
    finally:
        env.close()

    from render.debug_renderer import DebugRenderer

    destination.mkdir(parents=True, exist_ok=False)
    record.save(destination / "replay.json")
    player = ReplayPlayer(record)
    renderer = DebugRenderer(figsize=(9.0, 6.0), dpi=80)
    lines = [
        f"Case: {row['case_id']}",
        f"Outcome: {row['outcome']}",
        f"Turn: {row['turn']}",
        f"Attacker decisions: {row['action_count']}",
        f"Engine actions: {len(record.actions)}",
        f"Sampling seed: {row['sampling_seed']}",
        f"Replay digest: {record.digest}",
        "",
    ]
    sections = []
    for index in range(len(record.actions) + 1):
        frame = player.frame() if index == 0 else player.step()
        title = (
            "Opening"
            if index == 0
            else f"Action {index - 1}: {format_action(frame.action)}"
        )
        details = [title, *(format_event(event) for event in frame.events)]
        lines.extend((*details, format_snapshot(frame.snapshot), ""))
        filename = f"frame-{index:04d}.png"
        renderer.save_png(
            frame.snapshot,
            destination / filename,
            last_action=frame.action,
            events=frame.events,
        )
        sections.append(
            f"<section><h2>{html.escape(title)}</h2><p>"
            + "<br>".join(html.escape(item) for item in details[1:])
            + f'</p><img loading="lazy" src="{filename}" alt="{html.escape(title)}"></section>'
        )
    (destination / "trajectory.txt").write_text("\n".join(lines) + "\n")
    (destination / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>"
        + html.escape(row["case_id"])
        + "</title><style>body{font:16px system-ui;max-width:960px;margin:auto}"
        + "img{max-width:100%}section{border-top:1px solid #aaa;padding:1em 0}</style>"
        + f"<h1>{html.escape(row['case_id'])}</h1><p>{html.escape(row['outcome'])} "
        + f"on turn {row['turn']} · {row['action_count']} attacker decisions · "
        + f"{len(record.actions)} engine actions</p>"
        + '<p><a href="trajectory.txt">Text trajectory</a> · '
        + '<a href="replay.json">Replay JSON</a></p>'
        + "".join(sections)
        + "\n"
    )
    return {
        "case_id": row["case_id"],
        "outcome": row["outcome"],
        "turn": row["turn"],
        "attacker_decisions": row["action_count"],
        "engine_actions": len(record.actions),
        "frames": len(record.actions) + 1,
        "replay_digest": record.digest,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-seed", type=int, default=20261023)
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    suite = TacticalSuite.load(args.suite)
    cases = tuple(
        case
        for case in suite.for_split("validation")
        if case.tactic == "concentrate_defender"
    )
    if not 1 <= args.count <= len(cases):
        raise ValueError("sample count is outside the validation pool")
    selected = random.Random(args.sample_seed).sample(cases, args.count)
    args.output.mkdir(parents=True)
    manifest = {
        "suite": str(args.suite.resolve()),
        "suite_digest": suite.digest,
        "split": "validation",
        "tactic": "concentrate_defender",
        "mode": "deterministic",
        "sample_seed": args.sample_seed,
        "selected_case_ids": [case.case_id for case in selected],
        "seeds": {},
    }
    links = []
    for seed in (0, 1):
        stage = args.run_root / f"seed{seed}" / "stage-3-concentrate_defender"
        checkpoint, config, report = _source(stage, suite)
        policy = load_entity_checkpoint(checkpoint)
        if policy.config != config:
            raise ValueError("checkpoint config differs from stage config")
        rows = {
            row["case_id"]: row
            for row in report["reports"]["concentrate_defender"]["episodes"]
            if row["deterministic"]
        }
        results = []
        for case in selected:
            path = args.output / f"seed{seed}" / case.case_id
            result = _replay(policy, suite, rows[case.case_id], path)
            results.append(result)
            links.append(
                f'<li><a href="seed{seed}/{case.case_id}/index.html">'
                f"Seed {seed} · {html.escape(case.case_id)}</a>: "
                f"{html.escape(result['outcome'])}, turn {result['turn']}, "
                f"{result['frames']} PNGs</li>"
            )
            print(
                f"Seed {seed}: {case.case_id} — {result['outcome']} "
                f"({result['frames']} frames)",
                flush=True,
            )
        manifest["seeds"][str(seed)] = {
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": _sha(checkpoint),
            "validation_report": stage.joinpath(
                "validation", f"step-{report['step']:09d}.json"
            )
            .resolve()
            .as_posix(),
            "results": results,
        }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (args.output / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Tactical replay review</title>"
        "<style>body{font:16px system-ui;max-width:900px;margin:auto}li{margin:.4em}</style>"
        "<h1>Concentrate-defender replays</h1><p>Same 10 randomly sampled "
        "validation maps for each seed; final stage-3 checkpoints; deterministic "
        "policy. Every engine action, including scripted defender actions, has a PNG."
        "</p><ul>" + "".join(links) + "</ul>\n"
    )
    print(f"Review: {args.output / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
