"""Replay every deterministic failure from a selected tactical warm-up checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path

from engine.scripted_defender import DefenderPolicy
from rl.tactical_batch_replay import _replay
from rl.tactical_evaluate import load_entity_checkpoint
from rl.tactical_scenarios import TacticalSuite

SCRIPTS = (
    ("aggressive", DefenderPolicy.AGGRESSIVE),
    ("heal_until_full", DefenderPolicy.HEAL_UNTIL_FULL),
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source(run: Path) -> tuple[dict, dict, Path, TacticalSuite]:
    manifest = json.loads((run / "manifest.json").read_text())
    checkpoint = run / "checkpoints" / "selected.zip"
    identity = _sha(checkpoint)
    if (
        manifest.get("stage") != "tactical-decision-warmup"
        or manifest.get("selected_checkpoint_sha256") != identity
    ):
        raise ValueError("selected warm-up checkpoint differs from manifest")
    suite = TacticalSuite.load(manifest["suite_path"])
    if suite.digest != manifest["suite_digest"]:
        raise ValueError("warm-up suite digest differs")
    matching = [
        path
        for path in sorted((run / "validation").glob("update-*.json"))
        if json.loads(path.read_text())["checkpoint_sha256"] == identity
    ]
    if len(matching) != 1:
        raise ValueError("selected checkpoint lacks one matching validation report")
    report = json.loads(matching[0].read_text())
    for script, _ in SCRIPTS:
        item = report["reports"][f"concentrate_defender:{script}"]
        if (
            item["checkpoint_sha256"] != identity
            or item["suite_digest"] != suite.digest
        ):
            raise ValueError(
                "defender validation report differs from selected checkpoint"
            )
    return manifest, report, checkpoint, suite


def replay_failures(run: Path, output: Path) -> dict:
    """Reproduce both scripted-defender reports and save every action frame."""
    if output.exists():
        raise FileExistsError(output)
    manifest, report, checkpoint, suite = _source(run)
    policy = load_entity_checkpoint(checkpoint)
    output.mkdir(parents=True)
    results = []
    links = []
    for script, defender_policy in SCRIPTS:
        rows = report["reports"][f"concentrate_defender:{script}"]["episodes"]
        failures = [row for row in rows if row["deterministic"] and not row["captured"]]
        for row in failures:
            destination = output / script / row["case_id"]
            result = _replay(
                policy,
                suite,
                row,
                destination,
                defender_policy_override=defender_policy,
            )
            results.append({"script": script, **result})
            relative = f"{script}/{row['case_id']}/index.html"
            links.append(
                f'<li><a href="{html.escape(relative)}">{html.escape(script)} · '
                f"{html.escape(row['case_id'])}</a> — {html.escape(result['outcome'])}, "
                f"turn {result['turn']}, {result['frames']} frames</li>"
            )
            print(
                f"{script}: {row['case_id']} — {result['outcome']} "
                f"({result['frames']} frames)",
                flush=True,
            )
    summary = {
        "seed": manifest["seed"],
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha(checkpoint),
        "suite_digest": suite.digest,
        "validation_update": report["update"],
        "mode": "deterministic",
        "failures_by_script": {
            script: sum(row["script"] == script for row in results)
            for script, _ in SCRIPTS
        },
        "results": results,
    }
    (output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Tactical warm-up failures</title>"
        "<style>body{font:16px system-ui;max-width:900px;margin:auto}li{margin:.4em}</style>"
        f"<h1>Seed {manifest['seed']} selected warm-up failures</h1>"
        f"<p>Checkpoint validation update {report['update']}. Deterministic failures "
        "against both defender scripts. Every recorded action has a PNG, including "
        "EndTurn and its resulting effects.</p><ul>" + "".join(links) + "</ul>\n"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = replay_failures(args.run, args.output)
    print(
        json.dumps(
            {
                "failures_by_script": result["failures_by_script"],
                "output": str(args.output),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
