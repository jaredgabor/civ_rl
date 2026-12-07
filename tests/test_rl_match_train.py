"""SP06 checkpoint, resume, timing, and evaluation protocol tests."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import pytest

from rl.match_evaluate import evaluate_checkpoint
from rl.match_observation import match_contract_versions
from rl.match_scenarios import DEFAULT_BANK
from rl.match_train import TrainSettings, train
from rl.match_transfer import make_match_model


def _source(tmp_path: Path) -> Path:
    parent = tmp_path / "source"
    parent.mkdir()
    checkpoint = parent / "initial.zip"
    make_match_model(0).save(checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (parent / "conversion.json").write_text(
        json.dumps(
            {
                "seed": 0,
                "target_sha256": digest,
                "target_contract_versions": match_contract_versions(),
            }
        )
    )
    return checkpoint


def _settings(**overrides) -> TrainSettings:
    return replace(
        TrainSettings(
            steps=8,
            eval_every=8,
            eval_cases=1,
            n_envs=1,
            n_steps=4,
            batch_size=4,
            n_epochs=1,
            env_mode="dummy",
            device="cpu",
        ),
        **overrides,
    )


def test_train_settings_and_parent_receipt_validation(tmp_path) -> None:
    _settings().validate()
    with pytest.raises(ValueError, match="divisibility"):
        _settings(steps=7).validate()
    source = _source(tmp_path)
    receipt = source.with_name("conversion.json")
    data = json.loads(receipt.read_text())
    data["target_sha256"] = "bad"
    receipt.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="receipt"):
        train(
            seed=0,
            checkpoint=source,
            output=tmp_path / "bad-run",
            mixture={"elimination_3v3": 1.0},
            settings=_settings(),
        )
    assert not (tmp_path / "bad-run").exists()


def test_short_train_selects_then_resumes_without_losing_optimizer(
    tmp_path, monkeypatch
) -> None:
    source = _source(tmp_path)
    output = tmp_path / "run"

    def fake_evaluate(checkpoint, bank, config, families, settings, directory):
        directory.mkdir()
        (directory / "report.json").write_text("{}")
        return {
            "step": int(checkpoint.stem.split("-")[-1]),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "report": str(directory / "report.json"),
            "episodes": 32,
            "elapsed_seconds": 0.01,
            "match_score": 0.625,
            "action_guard_hits": 0,
        }

    monkeypatch.setattr("rl.match_train._evaluate", fake_evaluate)
    first = train(
        seed=0,
        checkpoint=source,
        output=output,
        mixture={"elimination_3v3": 1.0},
        settings=_settings(),
    )
    assert first["status"] == "complete" and first["latest_step"] == 8
    assert first["selected_step"] == 8 and first["evaluations"][0]["episodes"] == 32
    latest = output / "checkpoints/latest.zip"
    assert first["latest_sha256"] == hashlib.sha256(latest.read_bytes()).hexdigest()
    from sb3_contrib import MaskablePPO

    before = MaskablePPO.load(latest, device="cpu")
    assert before._n_updates == 2
    resumed = train(
        seed=0,
        checkpoint=latest,
        output=output,
        resume=True,
        mixture={"elimination_3v3": 1.0},
        settings=_settings(steps=12),
    )
    after = MaskablePPO.load(latest, device="cpu")
    assert resumed["status"] == "complete" and resumed["latest_step"] == 12
    assert resumed["resume_count"] == 1 and after._n_updates == 3
    assert len(resumed["evaluations"]) == 1
    assert (output / "episodes.csv").read_text().startswith("step,case_id,")
    assert (
        "reward_learner_potential"
        in (output / "episodes.csv").read_text().splitlines()[0]
    )
    assert (output / "logs/initial/progress.csv").is_file()
    assert (output / "logs/resume-01/progress.csv").is_file()

    transferred = train(
        seed=0,
        checkpoint=output / "checkpoints/selected.zip",
        output=tmp_path / "next-stage",
        mixture={"elimination_3v3": 0.5, "elimination_3v2": 0.5},
        settings=_settings(steps=4, eval_every=4),
    )
    transferred_model = MaskablePPO.load(
        tmp_path / "next-stage/checkpoints/latest.zip", device="cpu"
    )
    assert transferred["stage"] == "sp07-scripted-curriculum"
    assert transferred["source_lineage"]["parent_selected_step"] == 8
    assert transferred["latest_step"] == transferred_model.num_timesteps == 4
    assert transferred_model._n_updates == 3


def test_stage_transfer_rejects_mismatched_selected_checkpoint(
    tmp_path, monkeypatch
) -> None:
    source = _source(tmp_path)

    def fake_evaluate(checkpoint, bank, config, families, settings, directory):
        directory.mkdir()
        (directory / "report.json").write_text("{}")
        return {
            "step": 4,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "report": str(directory / "report.json"),
            "episodes": 0,
            "elapsed_seconds": 0.0,
            "match_score": 0.5,
            "action_guard_hits": 0,
        }

    monkeypatch.setattr("rl.match_train._evaluate", fake_evaluate)
    parent = tmp_path / "parent"
    train(
        seed=0,
        checkpoint=source,
        output=parent,
        mixture={"elimination_3v3": 1.0},
        settings=_settings(steps=4, eval_every=4),
    )
    selected = parent / "checkpoints/selected.zip"
    with pytest.raises(ValueError, match="selected parent"):
        train(
            seed=1,
            checkpoint=selected,
            output=tmp_path / "wrong-seed",
            mixture={"elimination_3v2": 1.0},
            settings=_settings(steps=4, eval_every=4),
        )
    assert not (tmp_path / "wrong-seed").exists()


def test_cap_preserves_initial_latest_for_resume(tmp_path) -> None:
    source = _source(tmp_path)
    output = tmp_path / "capped"
    result = train(
        seed=0,
        checkpoint=source,
        output=output,
        mixture={"elimination_3v3": 1.0},
        settings=_settings(steps=4, eval_every=4, max_seconds=1e-9),
    )
    assert result["status"] == "wall_time_cap" and result["latest_step"] == 0
    assert (output / "checkpoints/latest.zip").is_file()


def test_target_completion_takes_precedence_over_cap_after_evaluation(
    tmp_path, monkeypatch
) -> None:
    source = _source(tmp_path)
    clock = {"after_evaluation": False}

    def clock_after_evaluation() -> float:
        return perf_counter() + (1000 if clock["after_evaluation"] else 0)

    def fake_evaluate(checkpoint, bank, config, families, settings, directory):
        clock["after_evaluation"] = True
        directory.mkdir()
        (directory / "report.json").write_text("{}")
        return {
            "step": 4,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "report": str(directory / "report.json"),
            "episodes": 0,
            "elapsed_seconds": 0.0,
            "match_score": 0.5,
            "action_guard_hits": 0,
        }

    monkeypatch.setattr("rl.match_train._evaluate", fake_evaluate)
    monkeypatch.setattr("rl.match_train.perf_counter", clock_after_evaluation)
    result = train(
        seed=0,
        checkpoint=source,
        output=tmp_path / "complete",
        mixture={"elimination_3v3": 1.0},
        settings=_settings(steps=4, eval_every=4, max_seconds=100),
    )
    assert result["status"] == "complete" and result["latest_step"] == 4


def test_evaluator_reports_both_seats_initiatives_and_modes(tmp_path) -> None:
    checkpoint = _source(tmp_path)
    report = evaluate_checkpoint(
        checkpoint,
        DEFAULT_BANK,
        families=("elimination_3v3",),
        cases_per_family=1,
        output=tmp_path / "evaluation",
    )
    assert report["episodes"] == 32
    assert {row["learner_owner"] for row in report["rows"]} == {"attacker", "defender"}
    assert {row["initiative"] for row in report["rows"]} == {"attacker", "defender"}
    assert {row["mode"] for row in report["rows"]} == {"deterministic", "stochastic"}
    assert len(report["by_style"]) == 8
    assert (tmp_path / "evaluation/episodes.csv").is_file()
    second = evaluate_checkpoint(
        checkpoint,
        DEFAULT_BANK,
        families=("elimination_3v3",),
        cases_per_family=1,
    )
    assert report["rows"] == second["rows"]
