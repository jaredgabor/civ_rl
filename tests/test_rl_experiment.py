"""Shared R06 budget and labeled checkpoint continuation."""

import json
from dataclasses import replace

import pytest

pytest.importorskip("sb3_contrib")
import torch
from sb3_contrib import MaskablePPO

from rl.config import AgentConfig
from rl.experiment import ExperimentBudget
from rl.train import train

SMALL = replace(AgentConfig(), n_envs=2, n_steps=16, batch_size=16, n_epochs=1)


def test_budget_initialize_materializes_an_empty_compatible_ledger(tmp_path) -> None:
    budget = ExperimentBudget(tmp_path / "experiment", max_actions=96, max_seconds=10)
    summary = budget.initialize()
    assert budget.path.is_file()
    assert summary["runs"] == []
    assert summary["remaining_actions"] == 96
    assert budget.initialize() == summary


def test_budget_reserves_rounded_rollouts_and_charges_actual_runs(tmp_path) -> None:
    budget = ExperimentBudget(tmp_path / "experiment", max_actions=96, max_seconds=10)
    first = budget.root / "first"
    assert (
        budget.claim(
            first, seed=0, stage="smoke", requested_actions=33, rollout_size=32
        )
        == 10
    )
    with pytest.raises(RuntimeError, match="active"):
        budget.claim(
            budget.root / "second",
            seed=0,
            stage="pilot",
            requested_actions=32,
            rollout_size=32,
        )
    budget.finish(first, actual_actions=64, elapsed_seconds=2.5, status="complete")
    with pytest.raises(ValueError, match="action cap"):
        budget.claim(
            budget.root / "too-large",
            seed=0,
            stage="pilot",
            requested_actions=33,
            rollout_size=32,
        )
    second = budget.root / "second"
    assert (
        budget.claim(
            second, seed=0, stage="pilot", requested_actions=32, rollout_size=32
        )
        == 7.5
    )
    budget.finish(second, actual_actions=16, elapsed_seconds=3, status="failed")
    summary = budget.summary()
    assert (summary["used_actions"], summary["remaining_actions"]) == (80, 16)
    assert (summary["used_seconds"], summary["remaining_seconds"]) == (5.5, 4.5)
    with pytest.raises(ValueError, match="inside"):
        budget.claim(
            tmp_path / "outside",
            seed=0,
            stage="pilot",
            requested_actions=1,
            rollout_size=32,
        )
    budget.charge_evaluation(budget.root / "eval", elapsed_seconds=0.5)
    assert budget.summary()["used_seconds"] == 6.0
    with pytest.raises(FileExistsError):
        budget.charge_evaluation(budget.root / "eval", elapsed_seconds=0.5)


def test_budget_revision_preserves_charges_and_records_reason(tmp_path) -> None:
    budget = ExperimentBudget(tmp_path / "experiment", max_actions=96, max_seconds=10)
    run = budget.root / "smoke"
    budget.claim(run, seed=0, stage="smoke", requested_actions=32, rollout_size=32)
    with pytest.raises(RuntimeError, match="active"):
        budget.revise_limits(max_actions=128, max_seconds=12, reason="review")
    budget.finish(run, actual_actions=32, elapsed_seconds=2, status="complete")
    with pytest.raises(ValueError, match="cannot reduce"):
        budget.revise_limits(max_actions=95, max_seconds=12, reason="bad")
    revised = budget.revise_limits(
        max_actions=96, max_seconds=15, reason="approved preflight revision"
    )
    assert revised["used_actions"] == 32
    assert revised["used_seconds"] == 2
    assert revised["remaining_seconds"] == 13
    assert revised["limit_revisions"] == [
        {
            "from": {"max_actions": 96, "max_seconds": 10.0},
            "to": {"max_actions": 96, "max_seconds": 15.0},
            "reason": "approved preflight revision",
        }
    ]


def test_training_continues_weights_and_selection_with_shared_budget(tmp_path) -> None:
    root = tmp_path / "experiment"
    parent, child = root / "parent", root / "child"
    first = train(
        seed=0,
        total_timesteps=32,
        directory=parent,
        config=SMALL,
        validation_seeds=(30000,),
        experiment_root=root,
        stage="smoke",
    )
    assert first.actual_timesteps == first.cumulative_timesteps == 32
    parent_manifest_path = parent / "manifest.json"
    parent_manifest = json.loads(parent_manifest_path.read_text())
    parent_manifest["contract_versions"]["reward"] = 2
    parent_manifest["reward_parameters"]["capture_action_bonus"] = 0.01
    parent_manifest_path.write_text(json.dumps(parent_manifest))
    second = train(
        seed=0,
        total_timesteps=32,
        directory=child,
        config=SMALL,
        validation_seeds=(30000,),
        experiment_root=root,
        stage="pilot",
        resume_from=parent / "checkpoints" / "latest.zip",
    )
    assert (
        second.actual_timesteps,
        second.start_timesteps,
        second.cumulative_timesteps,
    ) == (32, 32, 64)
    assert second.optimizer_updates >= 1
    parent_model = MaskablePPO.load(parent / "checkpoints" / "latest.zip", device="cpu")
    child_initial = MaskablePPO.load(
        child / "checkpoints" / "initial.zip", device="cpu"
    )
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            parent_model.policy.parameters(), child_initial.policy.parameters()
        )
    )
    manifest = json.loads((child / "manifest.json").read_text())
    assert manifest["parent_checkpoint"].endswith("parent/checkpoints/latest.zip")
    assert manifest["parent_checkpoint_sha256"]
    assert manifest["reward_contract_transition"] == {"from": 2, "to": 3}
    assert "uninterrupted equivalence is not claimed" in manifest["resume_semantics"]
    assert (child / "checkpoints" / "selected.zip").is_file()
    ledger = ExperimentBudget(root).summary()
    assert ledger["used_actions"] == 64
    assert len(ledger["runs"]) == 2
    with pytest.raises(ValueError, match="must match"):
        train(
            seed=1,
            total_timesteps=32,
            directory=root / "wrong",
            config=SMALL,
            validation_seeds=(30000,),
            experiment_root=root,
            resume_from=parent / "checkpoints" / "latest.zip",
        )
    with pytest.raises(ValueError, match="must match"):
        train(
            seed=0,
            total_timesteps=32,
            directory=root / "wrong-reward",
            config=replace(SMALL, reward_preset="legacy"),
            validation_seeds=(30000,),
            experiment_root=root,
            resume_from=parent / "checkpoints" / "latest.zip",
        )
