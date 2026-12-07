"""Step 1 vector metadata, manifest/reload, and resume identity checks."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from rl.actions import END_TURN_ID
from rl.baselines import ModelPolicy
from rl.config import AgentConfig
from rl.env import CivSiegeEnv
from rl.environment_spec import ACCEPTED_SUITE_DIGEST, EnvironmentSpec, PlacementSuite
from rl.placement_evaluate import build_cases
from rl.placements import make_placement
from rl.train import _resume_parent, train

SMOKE = replace(AgentConfig(), n_envs=2, n_steps=16, batch_size=16, n_epochs=1)


@pytest.fixture
def suite():
    rows = (
        make_placement((2, 5), ((0, 3), (0, 4)), (0, 5), split="train"),
        make_placement((3, 2), ((5, 0), (5, 1)), (5, 2), split="train"),
        make_placement((2, 5), ((0, 3), (0, 4)), (0, 5), split="validation"),
    )
    return PlacementSuite(Path("fixture"), ACCEPTED_SUITE_DIGEST, rows)


def test_vec_autoreset_keeps_ending_layout_metadata(suite):
    spec = EnvironmentSpec.train_pool()
    vec = DummyVecEnv([lambda: CivSiegeEnv(environment=spec, suite=suite)])
    vec.seed(19)
    vec.reset()
    for _ in range(20):
        ending = vec.envs[0]._info()
        observations, rewards, dones, infos = vec.step([END_TURN_ID])
    assert dones[0]
    assert infos[0]["layout_id"] == ending["layout_id"]
    assert infos[0]["split"] == ending["split"]
    assert infos[0]["suite_digest"] == ACCEPTED_SUITE_DIGEST
    assert infos[0]["terminal_observation"][34] == 1
    assert observations[0][34] == pytest.approx(1 / 20)
    assert vec.env_method("action_masks")[0].any()
    vec.close()


def test_training_smoke_reload_and_resume_contract(monkeypatch, suite, tmp_path):
    monkeypatch.setattr(PlacementSuite, "load", lambda _: suite)
    real_build_cases = build_cases
    monkeypatch.setattr(
        "rl.train.build_cases",
        lambda selected, bank: real_build_cases(selected, bank)[:2],
    )
    run = tmp_path / "placement-smoke"
    result = train(
        seed=4,
        total_timesteps=160,
        directory=run,
        config=SMOKE,
        eval_every=160,
        validation_seeds=(30000,),
        environment=EnvironmentSpec.train_pool(),
        suite_path="fixture",
    )
    assert result.actual_timesteps == 160 and result.optimizer_updates > 0
    assert result.invalid_actions == 0
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["version"] == 2
    assert manifest["environment_spec"] == EnvironmentSpec.train_pool().to_dict()
    assert manifest["validation_case_digests"]
    selection = json.loads((run / "selection.json").read_text())
    assert selection["criteria"][0] == "canonical_retention_gate"
    assert (
        run / "validation" / "step-000000000" / "placement" / "report.json"
    ).exists()
    assert (
        run / "validation" / "step-000000160" / "canonical" / "report.json"
    ).exists()
    model = ModelPolicy.load(run / "checkpoints" / "latest.zip")
    assert model.environment == EnvironmentSpec.train_pool()
    latest = MaskablePPO.load(run / "checkpoints" / "latest.zip", device="cpu")
    assert latest.num_timesteps == 160
    with (run / "episodes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert all(row["split"] in ("train", "canonical") for row in rows)
    assert all(row["suite_digest"] == ACCEPTED_SUITE_DIGEST for row in rows)
    with pytest.raises(ValueError, match="must match"):
        _resume_parent(
            run / "checkpoints" / "latest.zip",
            seed=4,
            config=SMOKE,
            validation_seeds=(30000,),
            environment=EnvironmentSpec.train_pool(),
            validation_case_digests={"placement_validation": "wrong"},
        )
    with pytest.raises(ValueError, match="must match"):
        train(
            seed=4,
            total_timesteps=32,
            directory=tmp_path / "bad-resume",
            config=SMOKE,
            validation_seeds=(30000,),
            resume_from=run / "checkpoints" / "latest.zip",
        )
    assert not (tmp_path / "bad-resume").exists()
