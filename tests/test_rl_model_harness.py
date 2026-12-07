"""MM05 model-family training, persistence, evaluation, and audit coverage."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from rl.baselines import ModelPolicy
from rl.config import AgentConfig
from rl.environment_spec import ACCEPTED_SUITE_DIGEST, EnvironmentSpec, PlacementSuite
from rl.evaluate import evaluate
from rl.model import CANDIDATE_SCORER, EXPECTED_PARAMETER_COUNT, LEGACY_MLP
from rl.placement_evaluate import (
    ReferenceControllerPolicy,
    audit_candidate_sidecar,
    build_cases,
    evaluate_cases,
)
from rl.placements import make_placement
from rl.train import _resume_parent, train

SMOKE = replace(AgentConfig(), n_envs=2, n_steps=16, batch_size=16, n_epochs=1)


def test_candidate_train_reload_resume_and_reject_mismatches(tmp_path) -> None:
    first = tmp_path / "candidate-first"
    result = train(
        seed=17,
        total_timesteps=32,
        directory=first,
        config=SMOKE,
        eval_every=32,
        validation_seeds=(30_000,),
        model_family=CANDIDATE_SCORER,
    )
    assert result.invalid_actions == 0
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["model"] == {
        "family": CANDIDATE_SCORER,
        "version": 1,
        "parameter_count": EXPECTED_PARAMETER_COUNT,
        "candidate_capacity": 256,
        "state_size": 193,
        "descriptor_size": 42,
        "action_key_size": 7,
        "state_hidden_size": 64,
        "action_hidden_size": 32,
        "scorer_hidden_size": 64,
    }
    loaded = ModelPolicy.load(first / "checkpoints" / "latest.zip")
    assert loaded.model_family == CANDIDATE_SCORER
    report = evaluate(
        loaded,
        sampling_seeds=(30_000,),
        deterministic=True,
        config=SMOKE,
    )
    assert report.summary["invalid_actions"] == 0
    assert report.to_dict()["contract_versions"]["action"] == 2
    fresh = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from rl.baselines import ModelPolicy; "
                f"p=ModelPolicy.load({str(first / 'checkpoints' / 'latest.zip')!r}); "
                "assert p.model_family == 'candidate_scorer'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fresh.returncode == 0, fresh.stdout + fresh.stderr

    second = tmp_path / "candidate-second"
    resumed = train(
        seed=17,
        total_timesteps=32,
        directory=second,
        config=SMOKE,
        eval_every=32,
        validation_seeds=(30_000,),
        resume_from=first / "checkpoints" / "latest.zip",
        model_family=CANDIDATE_SCORER,
    )
    assert resumed.start_timesteps == 32
    assert resumed.cumulative_timesteps == 64
    with pytest.raises(ValueError, match="parent seed, config, contracts"):
        _resume_parent(
            first / "checkpoints" / "latest.zip",
            seed=17,
            config=SMOKE,
            validation_seeds=(30_000,),
            environment=EnvironmentSpec(),
            model_family=LEGACY_MLP,
        )
    with pytest.raises(ValueError, match="parent seed, config, contracts"):
        _resume_parent(
            first / "checkpoints" / "latest.zip",
            seed=17,
            config=SMOKE,
            validation_seeds=(30_000,),
            environment=EnvironmentSpec(),
            model_family=CANDIDATE_SCORER,
            candidate_capacity=128,
        )


def test_reference_candidate_sidecar_rebuilds_without_live_environment() -> None:
    rows = (make_placement((2, 5), ((0, 3), (0, 4)), (0, 5), split="validation"),)
    suite = PlacementSuite(Path("fixture"), ACCEPTED_SUITE_DIGEST, rows)
    cases = build_cases(suite, "placement_validation")[:1]
    report = evaluate_cases(
        ReferenceControllerPolicy(),
        suite,
        cases,
        model_family=CANDIDATE_SCORER,
    )
    assert report.summary["deterministic"]["captures"] == 1
    assert report.to_dict()["evaluation_version"] == 6
    key = next(iter(report.replays))
    sidecar = report.sidecars[key]
    assert sidecar["action_ids"] is None
    assert sidecar["sidecar_version"] == 5
    assert all("candidate_list_digest" in step for step in sidecar["steps"])
    audit_candidate_sidecar(report.replays[key], sidecar)
    corrupted = {**sidecar, "steps": [dict(row) for row in sidecar["steps"]]}
    corrupted["steps"][0]["candidate_index"] += 1
    with pytest.raises((ValueError, IndexError), match="mapping"):
        audit_candidate_sidecar(report.replays[key], corrupted)
