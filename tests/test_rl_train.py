"""End-to-end masked training, artifacts, bounded stopping, and reload."""

import csv
import json
import math
import subprocess
import sys
from dataclasses import replace

import pytest

pytest.importorskip("sb3_contrib")
import torch
from sb3_contrib import MaskablePPO

from rl.baselines import ModelPolicy
from rl.config import AgentConfig
from rl.evaluate import evaluate
from rl.train import train

SMOKE = replace(AgentConfig(), n_envs=2, n_steps=16, batch_size=16, n_epochs=1)


def test_training_updates_saves_logs_and_reloads_in_fresh_process(tmp_path) -> None:
    root = tmp_path / "smoke"
    result = train(
        seed=0,
        total_timesteps=320,
        directory=root,
        config=SMOKE,
        eval_every=160,
        validation_seeds=(30000, 30001),
    )
    assert result.actual_timesteps == 320
    assert result.optimizer_updates >= 2
    assert result.invalid_actions == 0
    assert result.evaluations >= 2
    assert result.actions_per_second > 0
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["result"]["actual_timesteps"] == 320
    assert manifest["config"] == SMOKE.to_dict()
    assert manifest["reward_parameters"]["preset"] == "turn-damage-v2"
    assert (root / "selection.json").exists()
    assert list((root / "logs").glob("events.out.tfevents.*"))
    with (root / "logs" / "progress.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows and rows[-1].get("train/approx_kl")
    assert all(
        math.isfinite(float(row["train/approx_kl"]))
        for row in rows
        if row.get("train/approx_kl")
    )
    with (root / "episodes.csv").open() as stream:
        episodes = list(csv.DictReader(stream))
    assert episodes
    assert len(episodes) == result.completed_episodes
    first_engine_seeds = {}
    for row in episodes:
        first_engine_seeds.setdefault(int(row["environment"]), int(row["engine_seed"]))
    assert first_engine_seeds == {0: 0, 1: 1}
    assert all(
        row["outcome"] and math.isfinite(float(row["total_return"])) for row in episodes
    )
    assert all(
        row["reached_zero_hp_uncaptured"] in ("True", "False") for row in episodes
    )
    assert all(
        math.isclose(
            float(row["discounted_task_return"]),
            float(row["outcome_score"]),
            abs_tol=1e-9,
        )
        for row in episodes
    )
    assert all(abs(float(row["discounted_shaping_return"])) < 1e-9 for row in episodes)
    assert all(
        sum(
            int(row[f"{kind}_actions"])
            for kind in ("move", "melee", "ranged", "end_turn")
        )
        == int(row["actions"])
        for row in episodes
    )
    initial = MaskablePPO.load(root / "checkpoints" / "initial.zip", device="cpu")
    latest = MaskablePPO.load(root / "checkpoints" / "latest.zip", device="cpu")
    assert any(
        not torch.equal(a, b)
        for a, b in zip(initial.policy.parameters(), latest.policy.parameters())
    )
    assert all(torch.isfinite(p).all() for p in latest.policy.parameters())
    selected = ModelPolicy.load(root / "checkpoints" / "selected.zip")
    report = evaluate(
        selected, sampling_seeds=(30000,), deterministic=True, config=SMOKE
    )
    assert report.summary["invalid_actions"] == 0
    fresh = subprocess.run(
        [
            sys.executable,
            "-m",
            "rl.evaluate",
            "--model",
            str(root / "checkpoints" / "latest.zip"),
            "--mode",
            "deterministic",
            "--bank",
            "smoke",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fresh.returncode == 0, fresh.stdout + fresh.stderr
    assert json.loads(fresh.stdout)["invalid_actions"] == 0
    with pytest.raises(FileExistsError):
        train(seed=0, total_timesteps=32, directory=root, config=SMOKE)


def test_wall_budget_stops_after_update_and_keeps_latest(tmp_path) -> None:
    root = tmp_path / "timed"
    result = train(
        seed=1,
        total_timesteps=1024,
        directory=root,
        config=SMOKE,
        validation_seeds=(30000,),
        max_seconds=0.001,
    )
    assert result.stopped_for_time
    assert result.actual_timesteps < 1024
    assert result.optimizer_updates >= 1
    assert result.invalid_actions == 0
    assert (root / "checkpoints" / "latest.zip").exists()
    assert (root / "checkpoints" / "selected.zip").exists()
    assert json.loads((root / "manifest.json").read_text())["status"] == "complete"


def test_validation_callback_does_not_change_training_trajectory(tmp_path) -> None:
    early, late = tmp_path / "early", tmp_path / "late"
    train(
        seed=7,
        total_timesteps=64,
        directory=early,
        config=SMOKE,
        eval_every=32,
        validation_seeds=(30000,),
    )
    train(
        seed=7,
        total_timesteps=64,
        directory=late,
        config=SMOKE,
        eval_every=128,
        validation_seeds=(30000,),
    )
    first = MaskablePPO.load(early / "checkpoints" / "latest.zip", device="cpu")
    second = MaskablePPO.load(late / "checkpoints" / "latest.zip", device="cpu")
    assert all(
        torch.equal(a, b)
        for a, b in zip(first.policy.parameters(), second.policy.parameters())
    )


def test_invalid_budget_does_not_create_run(tmp_path) -> None:
    root = tmp_path / "invalid"
    with pytest.raises(ValueError, match="total_timesteps"):
        train(seed=0, total_timesteps=0, directory=root, config=SMOKE)
    assert not root.exists()
    with pytest.raises(ValueError, match="reserved"):
        train(
            seed=0,
            total_timesteps=32,
            directory=root,
            config=SMOKE,
            validation_seeds=(20000,),
        )
    assert not root.exists()
