"""MM06B gates, reproducible probes, and continuation contract."""

import json
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("sb3_contrib")
import torch

from rl import fixed_opening
from rl.baselines import ModelPolicy, cpu_threads
from rl.config import AgentConfig
from rl.model import CANDIDATE_SCORER
from rl.train import train


def test_gate_requires_distinct_consecutive_successes():
    history = []
    assert not fixed_opening.record_validation(history, 0, 1, 23)
    assert not fixed_opening.record_validation(history, 0, 1, 23)
    assert not fixed_opening.record_validation(history, 32, 0, 25)
    assert not fixed_opening.record_validation(history, 64, 1, 23)
    assert fixed_opening.record_validation(history, 96, 1, 24)
    assert not set(fixed_opening.VALIDATION_SEEDS) & set(
        fixed_opening.CONFIRMATION_SEEDS
    )


def test_selection_orders_capture_then_turns_then_actions():
    def score(rate, turns, actions):
        return fixed_opening.score(
            dict(
                capture_rate=rate, mean_capture_turn=turns, mean_capture_actions=actions
            )
        )

    assert score(1, 10, 50) > score(0.9, 3, 12)
    assert score(1, 3, 50) > score(1, 4, 12)
    assert score(1, 3, 12) > score(1, 3, 13)
    assert score(0.1, 20, 100) > score(0, None, None)


def test_fixed_opening_train_probe_and_resume(tmp_path):
    config = replace(AgentConfig(), n_envs=2, n_steps=16, batch_size=16, n_epochs=1)
    common = dict(
        seed=0,
        config=config,
        model_family=CANDIDATE_SCORER,
        fixed_opening_diagnostic=True,
        validation_seeds=fixed_opening.VALIDATION_SEEDS,
        eval_every=35840,
    )
    first = tmp_path / "first"
    train(total_timesteps=32, directory=first, **common)
    initial_probe = json.loads(
        (first / "validation/step-000000000/attack_probes.json").read_text()
    )
    assert len(initial_probe["states"]) == len(fixed_opening.PROBE_STEPS)
    for row in initial_probe["states"]:
        assert sum(row["mass"].values()) == pytest.approx(1, abs=1e-6)
        assert row["attack_mass"] > 0
    with cpu_threads(1):
        policy = ModelPolicy.load(first / "checkpoints/initial.zip")
        rng_before = torch.get_rng_state().clone()
        repeated = fixed_opening.attack_probes(policy.model, config, 256)
        assert torch.equal(rng_before, torch.get_rng_state())
        assert repeated == initial_probe
        for row in repeated["states"]:
            logits = np.array([a["logit"] for a in row["actions"]])
            probabilities = np.exp(logits - logits.max())
            probabilities /= probabilities.sum()
            assert probabilities == pytest.approx(
                [a["probability"] for a in row["actions"]], abs=1e-6
            )
    second = tmp_path / "second"
    result = train(
        total_timesteps=32,
        directory=second,
        resume_from=first / "checkpoints/latest.zip",
        **common,
    )
    assert result.start_timesteps == 32 and result.cumulative_timesteps == 64
    gate = json.loads((second / "learning_gate.json").read_text())
    assert [row["step"] for row in gate["history"]] == [0, 32, 64]
    with pytest.raises(ValueError, match="parent seed"):
        train(
            seed=0,
            total_timesteps=32,
            directory=tmp_path / "wrong",
            config=config,
            model_family=CANDIDATE_SCORER,
            validation_seeds=fixed_opening.VALIDATION_SEEDS,
            resume_from=first / "checkpoints/latest.zip",
        )
