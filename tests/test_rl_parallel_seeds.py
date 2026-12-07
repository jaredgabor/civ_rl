"""Independent training processes share no output directory or failure state."""

import json
import sys

import pytest

from rl.parallel_seeds import SeedJob, main, run_jobs


def test_two_jobs_can_run_together_and_keep_separate_logs(tmp_path):
    marker0 = tmp_path / "ready-0"
    marker1 = tmp_path / "ready-1"
    script = (
        "import pathlib, sys, time; "
        "own, other = map(pathlib.Path, sys.argv[1:]); "
        "own.write_text('ready'); "
        "deadline = time.monotonic() + 5; "
        "exec('while not other.exists() and time.monotonic() < deadline: "
        "time.sleep(0.01)\\n'); "
        "sys.exit(0 if other.exists() else 9)"
    )
    jobs = [
        SeedJob(0, (sys.executable, "-c", script, str(marker0), str(marker1))),
        SeedJob(1, (sys.executable, "-c", script, str(marker1), str(marker0))),
    ]
    summary = run_jobs(jobs, tmp_path / "logs", max_concurrent=2)

    assert {row["returncode"] for row in summary["runs"].values()} == {0}
    assert all(row["cpu_seconds"] >= 0 for row in summary["runs"].values())
    assert all(row["peak_rss_bytes"] > 0 for row in summary["runs"].values())
    assert marker0.read_text() == marker1.read_text() == "ready"
    assert (tmp_path / "logs" / "seed-0.log").is_file()
    assert (tmp_path / "logs" / "seed-1.log").is_file()
    assert json.loads((tmp_path / "logs" / "summary.json").read_text()) == summary


def test_failed_seed_does_not_prevent_other_seed_finishing(tmp_path):
    jobs = [
        SeedJob(0, (sys.executable, "-c", "raise SystemExit(7)")),
        SeedJob(1, (sys.executable, "-c", "print('finished')")),
    ]
    summary = run_jobs(jobs, tmp_path / "logs", max_concurrent=2)
    assert summary["runs"]["0"]["returncode"] == 7
    assert summary["runs"]["1"]["returncode"] == 0
    assert "finished" in (tmp_path / "logs" / "seed-1.log").read_text()


@pytest.mark.parametrize("same_seed", [False, True])
def test_cli_rejects_colliding_seed_identity_or_output(tmp_path, same_seed):
    checkpoint = tmp_path / "checkpoint.zip"
    checkpoint.write_bytes(b"checkpoint")
    defended = tmp_path / "defended.json"
    defended.write_text("{}")
    ea08 = tmp_path / "ea08.json"
    ea08.write_text("{}")
    args = [
        "--defended-suite",
        str(defended),
        "--ea08-suite",
        str(ea08),
        "--steps",
        "1024",
        "--log-dir",
        str(tmp_path / "logs"),
        "--run",
        "0",
        str(checkpoint),
        str(tmp_path / "out-0"),
        "--run",
        "0" if same_seed else "1",
        str(checkpoint),
        str(tmp_path / ("out-1" if same_seed else "out-0")),
    ]
    with pytest.raises(SystemExit, match="2"):
        main(args)
    assert not (tmp_path / "logs").exists()
    assert not (tmp_path / "out-0").exists()


def test_generic_trainer_receives_per_seed_paths_and_shared_options(
    tmp_path, monkeypatch
):
    checkpoint = tmp_path / "parent.zip"
    checkpoint.write_bytes(b"parent")
    captured = {}

    def fake_run(jobs, log_dir, max_concurrent, **kwargs):
        captured.update(jobs=jobs, log_dir=log_dir, count=max_concurrent, **kwargs)
        return {"runs": {str(job.seed): {"returncode": 0} for job in jobs}}

    monkeypatch.setattr("rl.parallel_seeds.run_jobs", fake_run)
    assert (
        main(
            [
                "--trainer-module",
                "rl.future_train",
                "--device",
                "mps",
                "--log-dir",
                str(tmp_path / "logs"),
                "--run",
                "0",
                str(checkpoint),
                str(tmp_path / "seed0"),
                "--run",
                "1",
                str(checkpoint),
                str(tmp_path / "seed1"),
                "--",
                "--suite",
                "suite.json",
                "--experiment-root",
                "runs/seed-{seed}",
                "--steps",
                "2048",
            ]
        )
        == 0
    )
    assert captured["count"] == 2
    assert captured["requested_device"] == "mps"
    assert captured["trainer_module"] == "rl.future_train"
    first, second = captured["jobs"]
    assert "rl.future_train" in first.command
    assert first.command[first.command.index("--seed") + 1] == "0"
    assert second.command[second.command.index("--seed") + 1] == "1"
    assert (
        first.command[first.command.index("--output") + 1]
        != second.command[second.command.index("--output") + 1]
    )
    assert first.command[first.command.index("--experiment-root") + 1] == "runs/seed-0"
    assert second.command[second.command.index("--experiment-root") + 1] == (
        "runs/seed-1"
    )
    assert first.command[-2:] == ("--device", "mps")


def test_generic_trainer_cannot_override_per_seed_paths(tmp_path):
    checkpoint = tmp_path / "parent.zip"
    checkpoint.write_bytes(b"parent")
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                "--trainer-module",
                "rl.future_train",
                "--log-dir",
                str(tmp_path / "logs"),
                "--run",
                "0",
                str(checkpoint),
                str(tmp_path / "seed0"),
                "--",
                "--seed=99",
            ]
        )
    assert not (tmp_path / "logs").exists()


def test_generic_trainer_can_use_resume_from_option(tmp_path, monkeypatch):
    checkpoint = tmp_path / "parent.zip"
    checkpoint.write_bytes(b"parent")
    captured = {}

    def fake_run(jobs, *_args, **_kwargs):
        captured["command"] = jobs[0].command
        return {"runs": {"0": {"returncode": 0}}}

    monkeypatch.setattr("rl.parallel_seeds.run_jobs", fake_run)
    assert (
        main(
            [
                "--trainer-module",
                "rl.train",
                "--parent-option",
                "resume-from",
                "--log-dir",
                str(tmp_path / "logs"),
                "--run",
                "0",
                str(checkpoint),
                str(tmp_path / "seed0"),
                "--",
                "--steps",
                "1024",
            ]
        )
        == 0
    )
    assert "--resume-from" in captured["command"]
    assert "--checkpoint" not in captured["command"]
