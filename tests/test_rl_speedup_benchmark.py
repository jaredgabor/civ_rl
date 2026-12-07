"""Bounded speed benchmarks reject invalid work and failed policy actions."""

import pytest
import torch

from rl.speedup_benchmark import InvalidActionGuard, _peak_rss_bytes, benchmark, main


def test_benchmark_rejects_invalid_sizes_before_loading_checkpoint(tmp_path):
    values = dict(
        checkpoint=tmp_path / "missing.zip",
        defended_suite=tmp_path / "missing-defended.json",
        ea08_suite=tmp_path / "missing-ea08.json",
        seed=0,
        vector="dummy",
        warmup_rollouts=0,
        timed_rollouts=1,
    )
    with pytest.raises(ValueError, match="timed_rollouts"):
        benchmark(**(values | {"timed_rollouts": 0}))
    with pytest.raises(ValueError, match="vector"):
        benchmark(**(values | {"vector": "unknown"}))
    with pytest.raises(ValueError, match="device"):
        benchmark(**(values | {"device": "unknown"}))


def test_unavailable_mps_is_reported_before_loading_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="MPS device is unavailable"):
        benchmark(
            checkpoint=tmp_path / "missing.zip",
            defended_suite=tmp_path / "missing-defended.json",
            ea08_suite=tmp_path / "missing-ea08.json",
            seed=0,
            vector="dummy",
            device="mps",
            warmup_rollouts=0,
            timed_rollouts=1,
        )


def test_invalid_action_guard_stops_benchmark_immediately():
    guard = InvalidActionGuard()
    guard.locals = {"infos": [{"invalid_action": False}, {}]}
    assert guard._on_step()
    guard.locals = {"infos": [{"invalid_action": True}]}
    with pytest.raises(RuntimeError, match="invalid action"):
        guard._on_step()
    assert guard.invalid_actions == 1


def test_existing_report_is_not_overwritten(tmp_path):
    output = tmp_path / "report.json"
    output.write_text("keep me")
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                "--checkpoint",
                "missing.zip",
                "--defended-suite",
                "missing.json",
                "--ea08-suite",
                "missing.json",
                "--vector",
                "dummy",
                "--output",
                str(output),
            ]
        )
    assert output.read_text() == "keep me"
    assert _peak_rss_bytes() > 0
