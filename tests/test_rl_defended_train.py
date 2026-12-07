"""D08 training preparation: checkpoint selection and safe validation timing."""

import json

import pytest
import torch

from rl.baselines import preserve_random_state
from rl.config import AgentConfig
from rl.defended_train import (
    ROLLOUT_SIZE,
    _check_finite_training_state,
    _Monitor,
    resolve_device,
    train,
    validation_score,
    warrior_gate,
)


def report(*, defensive=0.75, retention=0.9):
    def modes(rate):
        return {
            mode: {"capture_rate": rate} for mode in ("deterministic", "stochastic")
        }

    return {
        "summary": {
            "defender_policy": {
                "aggressive": modes(1.0),
                "defensive": modes(defensive),
                "passive": modes(0.75),
            },
            "family": {
                "ea08": modes(retention),
                "canonical": modes(1.0),
                "defended": modes(0.83),
            },
        }
    }


def test_warrior_score_protects_each_script_and_plain_retention():
    strong = report()
    assert warrior_gate(strong)["passes"]
    weak_script = report(defensive=0.5)
    assert not warrior_gate(weak_script)["passes"]
    assert validation_score(weak_script) < validation_score(strong)
    weak_retention = report(retention=0.8)
    assert not warrior_gate(weak_retention)["passes"]
    assert validation_score(weak_retention) < validation_score(strong)


def test_monitor_evaluates_after_rollout_update_and_saves_selection(
    tmp_path, monkeypatch
):
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "validation").mkdir()

    class FakeModel:
        num_timesteps = 100
        n_envs = 4
        policy = type(
            "Policy",
            (),
            {
                "state_dict": lambda self: {"weight": torch.tensor([1.0])},
                "optimizer": type("Optimizer", (), {"state": {}})(),
            },
        )()

        def save(self, path):
            path.write_bytes(b"checkpoint")

    monkeypatch.setattr("rl.defended_train.evaluate_bank", lambda *_: report())
    monitor = _Monitor(
        tmp_path,
        object(),
        object(),
        {"digest": "bank"},
        AgentConfig(),
        100,
        0.0,
        None,
        {},
    )
    monitor.model = FakeModel()
    monitor.next_eval = 100
    assert monitor._on_step()
    assert monitor.history == []  # Threshold reached before PPO updates.
    monitor.model.num_timesteps = 104
    assert monitor._on_step()
    assert monitor.next_eval == 200
    assert monitor.history[0]["selected"]
    assert (tmp_path / "checkpoints" / "selected.zip").read_bytes() == b"checkpoint"
    assert json.loads((tmp_path / "selection.json").read_text())["step"] == 104


def test_training_rejects_non_rollout_sizes_before_creating_output(tmp_path):
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="multiple"):
        train(
            seed=0,
            checkpoint="missing.zip",
            output=output,
            defended_suite_path="missing.json",
            ea08_suite_path="missing.json",
            steps=ROLLOUT_SIZE - 1,
        )
    assert not output.exists()


def test_device_selection_rejects_unavailable_mps(monkeypatch):
    assert resolve_device("cpu") == "cpu"
    with pytest.raises(ValueError, match="device"):
        resolve_device("cuda")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="unavailable"):
        resolve_device("mps")


def test_nonfinite_training_state_is_rejected():
    class FakePolicy:
        optimizer = type("Optimizer", (), {"state": {}})()

        def state_dict(self):
            return {"weight": torch.tensor([float("nan")])}

    model = type("Model", (), {"policy": FakePolicy()})()
    with pytest.raises(FloatingPointError, match="policy tensor"):
        _check_finite_training_state(model)


def test_validation_restores_mps_random_state(monkeypatch):
    state = torch.tensor([3], dtype=torch.uint8)
    monkeypatch.setattr(torch.mps, "get_rng_state", lambda: state.clone())
    monkeypatch.setattr(torch.mps, "set_rng_state", lambda value: state.copy_(value))
    with preserve_random_state(include_mps=True):
        state[0] = 9
    assert state.tolist() == [3]
