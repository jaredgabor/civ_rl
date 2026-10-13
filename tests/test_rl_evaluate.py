"""Seeded evaluation, baseline truth, masks, ranking, and exported artifacts."""

import json
import random
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("sb3_contrib")
import torch

from engine.actions import Move
from engine.traces import INITIAL_VICTORY_TRACE, play_trace
from replay.record import load_record
from rl.actions import encode_action
from rl.baselines import ModelPolicy, RandomLegalPolicy, ScriptedPolicy, UntrainedPolicy
from rl.config import AgentConfig
from rl.evaluate import (
    SEED_BANKS,
    evaluate,
    save_report,
    selection_score,
    wilson_interval,
)


def rng_states():
    state = np.random.get_state()
    return (
        random.getstate(),
        (state[0], state[1].tobytes(), *state[2:]),
        torch.random.get_rng_state().tolist(),
    )


def test_scripted_baseline_is_the_known_engine_win(tmp_path) -> None:
    report = evaluate(ScriptedPolicy(), sampling_seeds=(10000,), deterministic=True)
    assert report.summary["captures"] == 1
    assert report.summary["mean_capture_turn"] == 3
    assert report.summary["mean_actions"] == 12
    assert report.summary["capture_rate_wilson95"] is None
    assert report.episodes[0].reached_zero_hp_uncaptured
    assert not report.episodes[0].zero_hp_uncaptured
    record = report.replays["city_captured"]
    assert record.verify().snapshot() == play_trace(INITIAL_VICTORY_TRACE).snapshot()
    assert record.actions == INITIAL_VICTORY_TRACE.actions
    assert report.episodes[0].discounted_shaping_return == pytest.approx(0, abs=1e-12)
    assert report.episodes[0].discounted_task_return == pytest.approx(
        report.episodes[0].outcome_score
    )
    assert report.episodes[0].discounted_total_return == pytest.approx(
        report.episodes[0].outcome_score
    )
    assert report.summary["mean_capture_actions"] == 12
    assert report.summary["action_counts"]["end_turn"] == 2
    assert report.to_dict()["evaluation_version"] == 2
    output = save_report(report, tmp_path / "scripted")
    assert load_record(output / "city_captured.json").digest == record.digest
    sidecar = json.loads((output / "city_captured.rl.json").read_text())
    assert sidecar["replay_digest"] == record.digest
    assert sidecar["sidecar_version"] == 2
    assert sidecar["reward_parameters"]["timeout_damage_credit"] == 0.25
    assert [step["action_id"] for step in sidecar["steps"]] == [
        encode_action(action) for action in record.actions
    ]
    assert "captured city" in (output / "city_captured.txt").read_text()
    with pytest.raises(FileExistsError):
        save_report(report, output)


def test_random_sampling_is_reproducible_and_preserves_global_rngs() -> None:
    states = rng_states()
    first = evaluate(RandomLegalPolicy(), sampling_seeds=(10000, 10001))
    assert rng_states() == states
    second = evaluate(RandomLegalPolicy(), sampling_seeds=(10000, 10001))
    assert first.episodes == second.episodes
    assert first.sidecars == second.sidecars
    assert (
        first.episodes[0].action_sequence_sha256
        != first.episodes[1].action_sequence_sha256
    )
    assert all(item.action_count <= 140 for item in first.episodes)
    assert first.summary["invalid_actions"] == 0
    assert first.summary["mean_capture_actions"] is None
    assert first.summary["mean_timeout_city_hp"] is not None


def test_untrained_model_evaluation_is_masked_repeatable_and_never_trains() -> None:
    states = rng_states()
    policy = UntrainedPolicy(seed=0)
    assert rng_states() == states
    weights = [value.detach().clone() for value in policy.model.policy.parameters()]
    first = evaluate(policy, sampling_seeds=(30000, 30001))
    second = evaluate(policy, sampling_seeds=(30000, 30001))
    assert first.episodes == second.episodes and first.sidecars == second.sidecars
    assert rng_states() == states
    assert policy.model.num_timesteps == 0
    assert all(
        torch.equal(a, b) for a, b in zip(weights, policy.model.policy.parameters())
    )
    assert all(
        record.verify().state.outcome is not None for record in first.replays.values()
    )


def test_reward_presets_start_from_identical_weights_and_actions() -> None:
    current = AgentConfig(reward_preset="turn-damage-v2")
    legacy = AgentConfig(reward_preset="legacy")
    first = UntrainedPolicy(seed=5, config=current)
    second = UntrainedPolicy(seed=5, config=legacy)
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            first.model.policy.parameters(), second.model.policy.parameters()
        )
    )
    new_report = evaluate(first, sampling_seeds=(30000,), config=current)
    old_report = evaluate(second, sampling_seeds=(30000,), config=legacy)
    assert (
        new_report.episodes[0].action_sequence_sha256
        == old_report.episodes[0].action_sequence_sha256
    )
    assert new_report.episodes[0].outcome == old_report.episodes[0].outcome
    assert new_report.episodes[0].total_return != old_report.episodes[0].total_return


def test_scripted_and_random_baselines_work_in_both_presets() -> None:
    for preset in ("legacy", "turn-damage-v2"):
        config = AgentConfig(reward_preset=preset)
        scripted = evaluate(
            ScriptedPolicy(), sampling_seeds=(10000,), deterministic=True, config=config
        )
        random = evaluate(RandomLegalPolicy(), sampling_seeds=(10000,), config=config)
        assert scripted.summary["captures"] == 1
        assert random.summary["invalid_actions"] == 0
        assert scripted.episodes[0].action_count == 12


def test_masked_request_and_corrupt_action_mapping_fail_clearly(monkeypatch) -> None:
    class BrokenPolicy:
        label = "broken"

        def choose(self, *args, **kwargs):
            return 0  # Illegal opening move to (0,0).

    states = rng_states()
    with pytest.raises(RuntimeError, match="masked action 0 at step 0"):
        evaluate(BrokenPolicy(), sampling_seeds=(10000,))
    assert rng_states() == states
    wrong_but_legal = encode_action(Move(0, (3, 0)))
    monkeypatch.setattr("rl.baselines.encode_action", lambda action: wrong_but_legal)
    with pytest.raises(RuntimeError, match="wrapper/engine divergence at step 0"):
        evaluate(ScriptedPolicy(), sampling_seeds=(10000,), deterministic=True)


def test_seed_banks_and_deterministic_reporting_contract() -> None:
    assert not set(SEED_BANKS["validation"]) & set(SEED_BANKS["final"])
    assert len(SEED_BANKS["final"]) == 200
    with pytest.raises(ValueError, match="one deterministic"):
        evaluate(ScriptedPolicy(), sampling_seeds=(0, 1), deterministic=True)
    with pytest.raises(ValueError, match="unique"):
        evaluate(RandomLegalPolicy(), sampling_seeds=(0, 0))
    with pytest.raises(ValueError, match="stochastic"):
        evaluate(RandomLegalPolicy(), sampling_seeds=(0,), deterministic=True)


def test_wilson_interval_and_capture_based_selection() -> None:
    assert wilson_interval(0, 50) == pytest.approx((0, 0.0713476), abs=1e-6)
    assert wilson_interval(50, 50) == pytest.approx((0.9286524, 1), abs=1e-6)
    with pytest.raises(ValueError):
        wilson_interval(0, 0)
    deterministic = evaluate(ScriptedPolicy(), sampling_seeds=(0,), deterministic=True)
    won = deterministic.episodes[0]
    loss = replace(won, outcome="turn_limit", turn=20, total_return=100)
    slow = replace(won, turn=4)
    sampled = replace(deterministic, deterministic=False, episodes=(won, loss))
    failed_det = replace(deterministic, episodes=(loss,))
    assert selection_score(deterministic, sampled) > selection_score(
        failed_det, sampled
    )
    assert selection_score(
        deterministic, replace(sampled, episodes=(slow, slow))
    ) > selection_score(deterministic, sampled)
    assert selection_score(
        deterministic, replace(sampled, episodes=(won, won))
    ) > selection_score(deterministic, replace(sampled, episodes=(slow, slow)))


def test_scripted_cli_and_fresh_process_replay(tmp_path) -> None:
    output = tmp_path / "cli"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "rl.evaluate",
            "--baseline",
            "scripted",
            "--output",
            str(output),
            "--render",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["captures"] == 1
    assert (output / "city_captured-final.png").read_bytes().startswith(b"\x89PNG")
    replay = subprocess.run(
        [
            sys.executable,
            "-m",
            "replay.cli",
            "--input",
            str(output / "city_captured.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert replay.returncode == 0, replay.stdout + replay.stderr
    assert "status city_captured" in replay.stdout


def test_cli_preset_and_standalone_evaluation_budget(tmp_path) -> None:
    root = tmp_path / "experiment"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "rl.evaluate",
            "--baseline",
            "scripted",
            "--reward-preset",
            "legacy",
            "--mode",
            "deterministic",
            "--bank",
            "smoke",
            "--output",
            str(root / "evaluation"),
            "--experiment-root",
            str(root),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["captures"] == 1
    report = json.loads((root / "evaluation" / "report.json").read_text())
    assert report["reward_parameters"]["preset"] == "legacy"
    ledger = json.loads((root / "experiment.json").read_text())
    assert ledger["runs"][0]["stage"] == "evaluation"
    assert ledger["runs"][0]["elapsed_seconds"] > 0


def test_old_checkpoint_contract_fails_before_model_loading(tmp_path) -> None:
    folder = tmp_path / "old" / "checkpoints"
    folder.mkdir(parents=True)
    (folder.parent / "manifest.json").write_text(
        json.dumps(
            {
                "contract_versions": {
                    "config": 1,
                    "observation": 1,
                    "action": 1,
                    "reward": 1,
                }
            }
        )
    )
    with pytest.raises(ValueError, match="contract versions"):
        ModelPolicy.load(folder / "latest.zip")
