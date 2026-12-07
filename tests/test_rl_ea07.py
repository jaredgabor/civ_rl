"""EA07 launchers and cross-architecture fixed-opening probes."""

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("sb3_contrib")

from rl import ea07, ea07_open, fixed_opening
from rl.baselines import cpu_threads
from rl.config import AgentConfig
from rl.environment_spec import ACCEPTED_SUITE_DIGEST, EnvironmentSpec
from rl.model import (
    ENTITY_ATTENTION_SCORER,
    make_environment,
    make_model,
    model_metadata,
)
from rl.train import _transfer_parent


def test_prepare_freezes_protocol_and_shared_budget(tmp_path) -> None:
    root = tmp_path / "ea07"
    first = ea07.prepare_experiment(root)
    second = ea07.prepare_experiment(root)
    assert first == second
    assert first["protocol"]["actions_per_arm"] == 249_856
    assert first["budget"]["max_actions"] == 499_712
    assert first["budget"]["max_seconds"] == 10_800

    path = root / "ea07_protocol.json"
    altered = json.loads(path.read_text())
    altered["seed"] = 1
    path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="differs from the frozen contract"):
        ea07.prepare_experiment(root)


def test_launcher_supplies_exact_matched_controls(monkeypatch, tmp_path) -> None:
    calls = []
    sentinel = object()

    def fake_train(**kwargs):
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(ea07, "train", fake_train)
    for arm in ea07.ARM_SPECS:
        assert ea07.run_arm(tmp_path / "ea07", arm) is sentinel

    assert {call["model_family"] for call in calls} == {
        "candidate_scorer",
        "entity_attention_scorer",
    }
    assert {call["total_timesteps"] for call in calls} == {249_856}
    assert {call["eval_every"] for call in calls} == {35_840}
    assert {call["seed"] for call in calls} == {0}
    assert {call["experiment_max_actions"] for call in calls} == {499_712}
    assert {call["experiment_max_seconds"] for call in calls} == {10_800.0}
    assert {call["max_seconds"] for call in calls} == {3_600.0, 7_200.0}
    assert all(call["fixed_opening_diagnostic"] for call in calls)
    assert all(not call["fixed_opening_stop_on_success"] for call in calls)
    assert all(
        call["validation_seeds"] == fixed_opening.VALIDATION_SEEDS for call in calls
    )


def test_entity_attention_fixed_opening_probes_are_reproducible() -> None:
    config = replace(
        AgentConfig(), n_envs=1, n_steps=4, batch_size=4, n_epochs=1, torch_threads=1
    )
    env = make_environment(ENTITY_ATTENTION_SCORER, config=config)
    try:
        with cpu_threads(1):
            model = make_model(ENTITY_ATTENTION_SCORER, env, config=config, seed=707)
            first = fixed_opening.attack_probes(
                model, config, 256, ENTITY_ATTENTION_SCORER
            )
            second = fixed_opening.attack_probes(
                model, config, 256, ENTITY_ATTENTION_SCORER
            )
    finally:
        env.close()
    assert first == second
    assert len(first["states"]) == len(fixed_opening.PROBE_STEPS)
    for row in first["states"]:
        assert sum(row["mass"].values()) == pytest.approx(1, abs=1e-6)
        assert row["attack_mass"] > 0


def test_status_reports_unstarted_arms(tmp_path) -> None:
    root = tmp_path / "ea07"
    ea07.prepare_experiment(root)
    report = ea07.status(root)
    assert report["ea07_version"] == 1
    assert {arm: row["status"] for arm, row in report["arms"].items()} == {
        "candidate-scorer": "not_started",
        "entity-attention": "not_started",
    }


def test_open_launcher_freezes_selected_attention_transfer(
    monkeypatch, tmp_path
) -> None:
    checkpoint = tmp_path / "selected.zip"
    checkpoint.write_bytes(b"selected-attention-checkpoint")
    suite_path = tmp_path / "suite.json"
    suite_path.write_text("{}")
    monkeypatch.setattr(ea07_open, "SOURCE_CHECKPOINT", checkpoint)
    monkeypatch.setattr(
        ea07_open,
        "SOURCE_SHA256",
        hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(ea07_open, "SUITE_PATH", suite_path)
    monkeypatch.setattr(
        ea07_open.PlacementSuite,
        "load",
        lambda _: SimpleNamespace(digest=ACCEPTED_SUITE_DIGEST),
    )
    monkeypatch.setattr(ea07_open, "build_cases", lambda suite, bank: (bank,))
    monkeypatch.setattr(ea07_open, "cases_digest", lambda cases: str(cases))
    monkeypatch.setattr(
        ea07_open,
        "_transfer_parent",
        lambda *args, **kwargs: (
            {"stage": "ea07-entity-attention"},
            143_360,
            {},
            None,
            "ea07-to-open-placement",
        ),
    )
    calls = []
    sentinel = object()

    def fake_train(**kwargs):
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(ea07_open, "train", fake_train)
    root = tmp_path / "open"
    assert ea07_open.run_training(root) is sentinel
    call = calls[0]
    assert call["transfer_from"] == checkpoint
    assert call["model_family"] == ENTITY_ATTENTION_SCORER
    assert call["environment"] == EnvironmentSpec.train_pool()
    assert call["total_timesteps"] == 249_856
    assert call["eval_every"] == 35_840
    assert call["experiment_max_actions"] == 249_856
    assert call["experiment_max_seconds"] == 7_200
    assert ea07_open.status(root)["run"]["status"] == "not_started"


def test_attention_fixed_to_open_transfer_is_explicit(tmp_path) -> None:
    config = replace(
        AgentConfig(), n_envs=1, n_steps=4, batch_size=4, n_epochs=1, torch_threads=1
    )
    source = tmp_path / "source"
    checkpoint_dir = source / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    checkpoint = checkpoint_dir / "selected.zip"
    env = make_environment(ENTITY_ATTENTION_SCORER, config=config)
    try:
        with cpu_threads(1):
            model = make_model(ENTITY_ATTENTION_SCORER, env, config=config, seed=0)
            model.save(checkpoint)
    finally:
        env.close()
    (source / "manifest.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "stage": "ea07-entity-attention",
                "seed": 0,
                "config": config.to_dict(),
                "model": model_metadata(ENTITY_ATTENTION_SCORER, model=model),
                "environment_spec": EnvironmentSpec().to_dict(),
                "fixed_opening_protocol": fixed_opening.PROTOCOL,
                "fixed_opening_stop_on_success": False,
            }
        )
    )
    (source / "selection.json").write_text(json.dumps({"step": 0}))
    (source / "learning_gate.json").write_text(json.dumps({"passed": True}))

    parent, step, state, receipt, kind = _transfer_parent(
        checkpoint,
        None,
        seed=0,
        config=config,
        environment=EnvironmentSpec.train_pool(),
        validation_case_digests={"placement_validation": "fixture"},
        model_family=ENTITY_ATTENTION_SCORER,
        candidate_capacity=256,
    )
    assert parent["stage"] == "ea07-entity-attention"
    assert step == 0
    assert state["optimizer_updates"] == 0
    assert receipt is None
    assert kind == "ea07-to-open-placement"
