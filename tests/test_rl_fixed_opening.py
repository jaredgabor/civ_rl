"""MM06B-D gates, reproducible probes, and continuation contracts."""

import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sb3_contrib")
import torch
from sb3_contrib import MaskablePPO

from rl import fixed_opening
from rl.baselines import ModelPolicy, cpu_threads
from rl.config import AgentConfig
from rl.environment_spec import (
    ACCEPTED_SUITE_DIGEST,
    ACCEPTED_TERRAIN_SUITE_DIGEST,
    EnvironmentSpec,
    PlacementSuite,
    TerrainSuite,
)
from rl.model import CANDIDATE_SCORER
from rl.placement_evaluate import build_cases
from rl.placements import make_placement
from rl.terrain_layouts import TerrainLayout
from rl.train import train, training_state_identity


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


def test_mm06c_transfer_preserves_state_and_resumes_in_fresh_process(
    monkeypatch, tmp_path
):
    config = replace(AgentConfig(), n_envs=2, n_steps=16, batch_size=16, n_epochs=1)
    source = tmp_path / "source"
    train(
        seed=0,
        total_timesteps=32,
        directory=source,
        config=config,
        model_family=CANDIDATE_SCORER,
        fixed_opening_diagnostic=True,
        validation_seeds=fixed_opening.VALIDATION_SEEDS,
        eval_every=32,
    )
    checkpoint = (source / "checkpoints/selected.zip").resolve()
    selected = json.loads((source / "selection.json").read_text())
    confirmation = tmp_path / "confirmation.json"
    confirmation.write_text(
        json.dumps(
            {
                "version": fixed_opening.CONFIRMATION_VERSION,
                "protocol": fixed_opening.PROTOCOL,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": hashlib.sha256(
                    checkpoint.read_bytes()
                ).hexdigest(),
                "checkpoint_step": selected["step"],
                "deterministic": {
                    "episodes": 1,
                    "captures": 1,
                    "invalid_actions": 0,
                },
                "stochastic": {
                    "episodes": 100,
                    "captures": 99,
                    "invalid_actions": 0,
                },
                "passed": True,
            }
        )
    )
    rows = (
        make_placement((2, 5), ((0, 3), (0, 4)), (0, 5), split="train"),
        make_placement((3, 2), ((5, 0), (5, 1)), (5, 2), split="validation"),
    )
    suite = PlacementSuite(Path("fixture"), ACCEPTED_SUITE_DIGEST, rows)
    monkeypatch.setattr(PlacementSuite, "load", lambda _: suite)
    real_build_cases = build_cases
    monkeypatch.setattr(
        "rl.train.build_cases",
        lambda selected_suite, bank: real_build_cases(selected_suite, bank)[:2],
    )
    experiment = tmp_path / "mm06c"
    target = experiment / "target"
    transferred = train(
        seed=0,
        total_timesteps=32,
        directory=target,
        config=config,
        eval_every=32,
        validation_seeds=(30_000,),
        transfer_from=checkpoint,
        transfer_confirmation=confirmation,
        experiment_root=experiment,
        experiment_max_actions=990_208,
        experiment_max_seconds=7_200,
        environment=EnvironmentSpec.train_pool(),
        suite_path="fixture",
        model_family=CANDIDATE_SCORER,
    )
    assert transferred.start_timesteps == selected["step"]
    source_model = MaskablePPO.load(checkpoint, device="cpu")
    target_initial = MaskablePPO.load(target / "checkpoints/initial.zip", device="cpu")
    assert training_state_identity(source_model) == training_state_identity(
        target_initial
    )
    manifest = json.loads((target / "manifest.json").read_text())
    assert manifest["transfer"]["loaded_intact"] is True
    assert manifest["transfer"]["source_step"] == selected["step"]

    resumed = experiment / "resumed"
    result = train(
        seed=0,
        total_timesteps=32,
        directory=resumed,
        config=config,
        eval_every=32,
        validation_seeds=(30_000,),
        resume_from=target / "checkpoints/latest.zip",
        experiment_root=experiment,
        experiment_max_actions=990_208,
        experiment_max_seconds=7_200,
        environment=EnvironmentSpec.train_pool(),
        suite_path="fixture",
        model_family=CANDIDATE_SCORER,
    )
    assert result.start_timesteps == transferred.cumulative_timesteps
    child_manifest = json.loads((resumed / "manifest.json").read_text())
    assert child_manifest["transfer"] == manifest["transfer"]

    script = (
        "import json; from pathlib import Path; "
        "from rl.config import AgentConfig; "
        "from rl.environment_spec import EnvironmentSpec; "
        "from rl.train import _resume_parent; "
        f"p=Path({str((resumed / 'checkpoints/latest.zip').resolve())!r}); "
        "m=json.loads((p.parent.parent/'manifest.json').read_text()); "
        "_resume_parent(p, seed=m['seed'], config=AgentConfig.from_dict(m['config']), "
        "validation_seeds=tuple(m['validation_seeds']), "
        "environment=EnvironmentSpec.from_dict(m['environment_spec']), "
        "validation_case_digests=m['validation_case_digests'], "
        "model_family='candidate_scorer', candidate_capacity=256)"
    )
    fresh = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert fresh.returncode == 0, fresh.stdout + fresh.stderr

    with pytest.raises(ValueError, match="selected.zip"):
        train(
            seed=0,
            total_timesteps=32,
            directory=experiment / "wrong-source",
            config=config,
            validation_seeds=(30_000,),
            transfer_from=source / "checkpoints/latest.zip",
            transfer_confirmation=confirmation,
            experiment_root=experiment,
            experiment_max_actions=990_208,
            experiment_max_seconds=7_200,
            environment=EnvironmentSpec.train_pool(),
            suite_path="fixture",
            model_family=CANDIDATE_SCORER,
        )
    with pytest.raises(ValueError, match="exact experiment ledger"):
        train(
            seed=0,
            total_timesteps=32,
            directory=tmp_path / "unledgered-resume",
            config=config,
            validation_seeds=(30_000,),
            resume_from=target / "checkpoints/latest.zip",
            environment=EnvironmentSpec.train_pool(),
            suite_path="fixture",
            model_family=CANDIDATE_SCORER,
        )

    bad = json.loads(confirmation.read_text())
    bad["passed"] = False
    confirmation.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="does not authorize"):
        fixed_opening.validate_confirmation(confirmation, checkpoint)


def test_mm06d_transfer_filters_mountains_and_resumes_in_fresh_process(
    monkeypatch, tmp_path
):
    config = replace(AgentConfig(), n_envs=2, n_steps=8, batch_size=8, n_epochs=1)
    placements = (
        make_placement((2, 5), ((0, 3), (0, 4)), (0, 5), split="train"),
        make_placement((3, 2), ((5, 0), (5, 1)), (5, 2), split="validation"),
    )
    suite = PlacementSuite(Path("placement"), ACCEPTED_SUITE_DIGEST, placements)
    plains = tuple((2,) * 6 for _ in range(6))

    def terrain_layout(base, profile, suffix):
        return TerrainLayout(
            f"terrain-{suffix}-{profile}",
            base.split,
            base.layout_id,
            base.city,
            base.warriors,
            base.slinger,
            base.distance_stratum,
            base.direction_sector,
            base.city_location,
            base.edge_starts,
            profile,
            plains,
            (),
            0,
            0,
            0,
            (),
        )

    terrain_rows = (
        terrain_layout(placements[0], "hills", "train"),
        terrain_layout(placements[0], "mountains", "train"),
        terrain_layout(placements[0], "rivers", "train"),
        terrain_layout(placements[1], "hills", "validation"),
        terrain_layout(placements[1], "mountains", "validation"),
        terrain_layout(placements[1], "rivers", "validation"),
    )
    terrain_suite = TerrainSuite(
        Path("terrain"),
        Path("placement"),
        ACCEPTED_TERRAIN_SUITE_DIGEST,
        ACCEPTED_SUITE_DIGEST,
        terrain_rows,
    )
    monkeypatch.setattr(PlacementSuite, "load", lambda _: suite)
    monkeypatch.setattr(TerrainSuite, "load", lambda *_: terrain_suite)

    source = tmp_path / "source"
    train(
        seed=0,
        total_timesteps=16,
        directory=source,
        config=config,
        eval_every=16,
        validation_seeds=(30_000,),
        environment=EnvironmentSpec.train_pool(),
        suite_path="placement",
        model_family=CANDIDATE_SCORER,
    )
    checkpoint = source / "checkpoints/selected.zip"
    source_selection = json.loads((source / "selection.json").read_text())
    monkeypatch.setattr("rl.train.MM06D_SOURCE_STEP", source_selection["step"])
    monkeypatch.setattr(
        "rl.train.MM06D_SOURCE_SHA256",
        hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    )

    experiment = tmp_path / "experiment"
    target = experiment / "mountain-smoke"
    transferred = train(
        seed=0,
        total_timesteps=16,
        directory=target,
        config=config,
        eval_every=16,
        validation_seeds=(30_000,),
        transfer_from=checkpoint,
        experiment_root=experiment,
        experiment_max_actions=990_208,
        experiment_max_seconds=7_200,
        environment=EnvironmentSpec.mountain_train_pool(),
        suite_path="placement",
        terrain_suite_path="terrain",
        model_family=CANDIDATE_SCORER,
    )
    source_model = MaskablePPO.load(checkpoint, device="cpu")
    target_initial = MaskablePPO.load(target / "checkpoints/initial.zip", device="cpu")
    assert transferred.start_timesteps == source_selection["step"]
    assert training_state_identity(source_model) == training_state_identity(
        target_initial
    )
    manifest = json.loads((target / "manifest.json").read_text())
    assert manifest["transfer"]["kind"] == "mm06c-to-mm06d"
    assert manifest["transfer"]["loaded_intact"] is True
    assert set(manifest["validation_case_digests"]) == {"mountain_validation"}
    assert (
        manifest["environment_spec"] == EnvironmentSpec.mountain_train_pool().to_dict()
    )

    resumed = experiment / "mountain-pilot"
    train(
        seed=0,
        total_timesteps=16,
        directory=resumed,
        config=config,
        eval_every=16,
        validation_seeds=(30_000,),
        resume_from=target / "checkpoints/latest.zip",
        experiment_root=experiment,
        experiment_max_actions=990_208,
        experiment_max_seconds=7_200,
        environment=EnvironmentSpec.mountain_train_pool(),
        suite_path="placement",
        terrain_suite_path="terrain",
        model_family=CANDIDATE_SCORER,
    )
    script = (
        "import json; from pathlib import Path; "
        "from rl.config import AgentConfig; "
        "from rl.environment_spec import EnvironmentSpec; "
        "from rl.train import _resume_parent; "
        f"p=Path({str((resumed / 'checkpoints/latest.zip').resolve())!r}); "
        "m=json.loads((p.parent.parent/'manifest.json').read_text()); "
        "_resume_parent(p, seed=m['seed'], config=AgentConfig.from_dict(m['config']), "
        "validation_seeds=tuple(m['validation_seeds']), "
        "environment=EnvironmentSpec.from_dict(m['environment_spec']), "
        "validation_case_digests=m['validation_case_digests'], "
        "model_family='candidate_scorer', candidate_capacity=256)"
    )
    fresh = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert fresh.returncode == 0, fresh.stdout + fresh.stderr

    mountain_checkpoint = target / "checkpoints/selected.zip"
    mountain_selection = json.loads((target / "selection.json").read_text())
    monkeypatch.setattr("rl.train.MM06E_SOURCE_STEP", mountain_selection["step"])
    monkeypatch.setattr(
        "rl.train.MM06E_SOURCE_SHA256",
        hashlib.sha256(mountain_checkpoint.read_bytes()).hexdigest(),
    )
    core_target = experiment / "core-smoke"
    core_transfer = train(
        seed=0,
        total_timesteps=16,
        directory=core_target,
        config=config,
        eval_every=16,
        validation_seeds=(30_000,),
        transfer_from=mountain_checkpoint,
        experiment_root=experiment,
        experiment_max_actions=990_208,
        experiment_max_seconds=7_200,
        environment=EnvironmentSpec.core_terrain_train_pool(),
        suite_path="placement",
        terrain_suite_path="terrain",
        model_family=CANDIDATE_SCORER,
    )
    mountain_model = MaskablePPO.load(mountain_checkpoint, device="cpu")
    core_initial = MaskablePPO.load(
        core_target / "checkpoints/initial.zip", device="cpu"
    )
    assert core_transfer.start_timesteps == mountain_selection["step"]
    assert training_state_identity(mountain_model) == training_state_identity(
        core_initial
    )
    core_manifest = json.loads((core_target / "manifest.json").read_text())
    assert core_manifest["transfer"]["kind"] == "mm06d-to-mm06e"
    assert core_manifest["transfer"]["loaded_intact"] is True
    assert set(core_manifest["validation_case_digests"]) == {"core_terrain_validation"}
    assert (
        core_manifest["environment_spec"]
        == EnvironmentSpec.core_terrain_train_pool().to_dict()
    )

    monkeypatch.setattr("rl.train.MM06D_SOURCE_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="MM06D transfer"):
        train(
            seed=0,
            total_timesteps=16,
            directory=experiment / "bad-transfer",
            config=config,
            validation_seeds=(30_000,),
            transfer_from=checkpoint,
            experiment_root=experiment,
            experiment_max_actions=990_208,
            experiment_max_seconds=7_200,
            environment=EnvironmentSpec.mountain_train_pool(),
            suite_path="placement",
            terrain_suite_path="terrain",
            model_family=CANDIDATE_SCORER,
        )
