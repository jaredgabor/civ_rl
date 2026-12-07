"""Historical report parsing and same-step comparison without model loading."""

import json

import pytest

from rl.compare import compare_runs, save_comparison, summarize_report


def write_report(path, *, version, actions, outcome="turn_limit", missing=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    episodes = [
        {
            "sampling_seed": 10000 + i,
            "engine_seed": 0,
            "outcome": outcome,
            "turn": 20 if outcome == "turn_limit" else 3,
            "action_count": count,
            "city_hp": 100 if outcome == "turn_limit" else 0,
            **({} if missing else {"reached_zero_hp_uncaptured": False}),
        }
        for i, count in enumerate(actions)
    ]
    data = {
        "evaluation_version": version,
        "contract_versions": {"reward": version},
        "summary": {
            "mode": path.parent.name,
            "episodes": len(actions),
            "captures": sum(row["outcome"] == "city_captured" for row in episodes),
            "mean_actions": sum(actions) / len(actions),
        },
        "episodes": episodes,
    }
    path.write_text(json.dumps(data))


def make_run(root, *, seed, version, steps):
    root.mkdir(parents=True)
    (root / "manifest.json").write_text(
        json.dumps({"seed": seed, "status": "complete"})
    )
    for step in steps:
        base = root / "validation" / f"step-{step:09d}"
        actions = [140] * 44 + [139] * 6
        write_report(
            base / "stochastic" / "report.json",
            version=version,
            actions=actions,
            missing=version == 1,
        )
        write_report(
            base / "deterministic" / "report.json",
            version=version,
            actions=[140],
            missing=version == 1,
        )


def test_v1_historical_shape_preserves_missing_metrics(tmp_path) -> None:
    old = tmp_path / "old"
    make_run(old, seed=0, version=1, steps=(0, 249856))
    report = summarize_report(
        old / "validation" / "step-000249856" / "stochastic" / "report.json"
    )
    assert report["captures"] == 0
    assert report["mean_actions"] == pytest.approx(139.88)
    assert report["mean_capture_turn"] is None
    assert report["mean_capture_actions"] is None
    assert report["reached_zero_hp_uncaptured_count"] is None
    assert report["action_counts"] is None


def test_comparison_marks_unmatched_steps_and_exports_curves(tmp_path) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    make_run(old, seed=0, version=1, steps=(0, 249856))
    make_run(new, seed=0, version=2, steps=(0, 10240, 249856))
    comparison = compare_runs([("historic", 0, old), ("new", 0, new)])
    assert comparison["common_steps"] == [0, 249856]
    assert comparison["unmatched_steps"] == {"historic:0": [], "new:0": [10240]}
    save_comparison(comparison, tmp_path / "comparison")
    markdown = (tmp_path / "comparison" / "comparison.md").read_text()
    assert "0/50" in markdown and "139.88" in markdown
    assert "unavailable" in markdown
    assert (tmp_path / "comparison" / "curves.png").read_bytes().startswith(b"\x89PNG")
