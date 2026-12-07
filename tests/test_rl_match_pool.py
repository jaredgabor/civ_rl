"""Frozen opponent pool, isolation, and paired payoff checks for SP08."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import replace

import pytest
import torch
from sb3_contrib import MaskablePPO

from engine.actions import EndTurn
from engine.matches import opponent
from rl.match_env import MatchCivEnv
from rl.match_observation import match_contract_versions
from rl.match_payoff import evaluate_payoffs
from rl.match_pool import FrozenPolicyOpponent, OpponentPool, create_pool
from rl.match_scenarios import GeneratorConfig, generate_case
from rl.match_train import TrainSettings, train
from rl.match_transfer import make_match_model


def _source(tmp_path):
    source = tmp_path / "parent.zip"
    make_match_model(0).save(source)
    return source


def _pool(tmp_path, *, history=True):
    source = _source(tmp_path)
    destination = tmp_path / "pool"
    create_pool(
        destination,
        latest=("latest", source),
        historical=(("anchor", source),) if history else (),
    )
    return destination / "manifest.json"


def test_pool_snapshots_sampling_cache_and_hash_guard(tmp_path) -> None:
    manifest_path = _pool(tmp_path)
    pool = OpponentPool(manifest_path, max_resident=1)
    assert len(pool.entries) == 2
    rng = random.Random(4)
    counts = {name: 0 for name in ("latest", "anchor", "script")}
    for index in range(500):
        name, _ = pool.sample(rng, index)
        counts["script" if name.startswith("script:") else name] += 1
    assert 220 < counts["latest"] < 280
    assert 120 < counts["anchor"] < 180
    assert 75 < counts["script"] < 125
    assert len(pool.resident_ids) <= 1
    assert pool.model("latest").policy.training is False
    assert all(
        not value.requires_grad for value in pool.model("latest").policy.parameters()
    )

    snapshot = manifest_path.parent / "checkpoints/latest.zip"
    snapshot.write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="hash"):
        OpponentPool(manifest_path)


def test_no_history_renormalizes_to_latest_and_script(tmp_path) -> None:
    pool = OpponentPool(_pool(tmp_path, history=False))
    rng = random.Random(11)
    ids = [pool.sample(rng, index)[0] for index in range(200)]
    assert 140 < ids.count("latest") < 180
    assert all(name == "latest" or name.startswith("script:") for name in ids)


def test_frozen_opponent_uses_legal_actions_without_mutating_weights(tmp_path) -> None:
    pool = OpponentPool(_pool(tmp_path))
    model = pool.model("latest")
    weights = {key: value.clone() for key, value in model.policy.state_dict().items()}
    optimizer_state = len(model.policy.optimizer.state)
    spec = generate_case(
        GeneratorConfig.load(),
        family="elimination_3v3",
        index=0,
        stream_seed=17,
        split="training",
    ).spec
    env = MatchCivEnv(
        spec,
        learner_owner=opponent(spec.initiative),
        opponent_factory=lambda seed: FrozenPolicyOpponent(model, seed),
        action_limit=30,
    )
    torch.manual_seed(812)
    rng_before = torch.get_rng_state().clone()
    _, reset_info = env.reset(seed=5)
    assert reset_info["opening_opponent_actions"]
    index = env.candidate_snapshot.actions.index(EndTurn(env.learner_owner))
    _, _, _, _, info = env.step(index)
    assert info["opponent_actions"] or env.game.result is not None
    assert len(env.game.actions) > 1
    torch.testing.assert_close(torch.get_rng_state(), rng_before)
    for key, value in model.policy.state_dict().items():
        torch.testing.assert_close(value, weights[key])
    assert len(model.policy.optimizer.state) == optimizer_state


def test_paired_payoff_has_both_seats_and_equal_pair_counts(tmp_path) -> None:
    report = evaluate_payoffs(_pool(tmp_path), cases_per_family=1)
    assert report["episodes"] == 32
    assert len(report["matrix"]) == 8
    assert all(row["games"] == 4 for row in report["matrix"])
    assert len({row["engine_seed"] for row in report["rows"]}) == 4
    assert {row["learner_owner"] for row in report["by_seat"]} == {
        "attacker",
        "defender",
    }
    assert all(
        row["wins"] + row["draws"] + row["losses"] == row["games"]
        for row in report["matrix"]
    )


def test_training_pool_records_digest_and_only_learner_actions(
    tmp_path, monkeypatch
) -> None:
    source = _source(tmp_path)
    pool_path = tmp_path / "pool"
    create_pool(pool_path, latest=("latest", source))

    def fake_evaluate(checkpoint, bank, config, families, settings, directory):
        directory.mkdir()
        (directory / "report.json").write_text("{}")
        return {
            "step": int(checkpoint.stem.split("-")[-1]),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "report": str(directory / "report.json"),
            "episodes": 1,
            "elapsed_seconds": 0.0,
            "match_score": 0.5,
            "action_guard_hits": 0,
        }

    monkeypatch.setattr("rl.match_train._evaluate", fake_evaluate)
    settings = replace(
        TrainSettings(),
        steps=4,
        eval_every=4,
        eval_cases=1,
        n_envs=1,
        n_steps=4,
        batch_size=4,
        n_epochs=1,
        env_mode="dummy",
        device="cpu",
    )
    # The initial source has a conversion receipt, as required by the runner.
    (tmp_path / "conversion.json").write_text(
        json.dumps(
            {
                "seed": 0,
                "target_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "target_contract_versions": match_contract_versions(),
            }
        )
    )
    initial = tmp_path / "initial.zip"
    initial.write_bytes(source.read_bytes())
    frozen_hash = hashlib.sha256(
        (pool_path / "checkpoints/latest.zip").read_bytes()
    ).hexdigest()
    result = train(
        seed=0,
        checkpoint=initial,
        output=tmp_path / "run",
        opponent_pool=pool_path / "manifest.json",
        mixture={"elimination_3v3": 1.0},
        settings=settings,
    )
    assert result["latest_step"] == 4
    assert result["stage"] == "sp08-frozen-opponent"
    assert (
        result["opponent_pool"]["sha256"]
        == hashlib.sha256((pool_path / "manifest.json").read_bytes()).hexdigest()
    )
    trained = MaskablePPO.load(tmp_path / "run/checkpoints/latest.zip", device="cpu")
    assert trained.num_timesteps == 4
    assert (
        hashlib.sha256((pool_path / "checkpoints/latest.zip").read_bytes()).hexdigest()
        == frozen_hash
    )
    assert "opponent_id" in (tmp_path / "run/episodes.csv").read_text().splitlines()[0]
    resumed = train(
        seed=0,
        checkpoint=tmp_path / "run/checkpoints/latest.zip",
        output=tmp_path / "run",
        opponent_pool=pool_path / "manifest.json",
        mixture={"elimination_3v3": 1.0},
        settings=replace(settings, steps=8),
        resume=True,
    )
    assert resumed["latest_step"] == 8 and resumed["resume_count"] == 1
    pool_manifest = pool_path / "manifest.json"
    modified = json.loads(pool_manifest.read_text())
    modified["policies"][0]["source"] = "changed after block started"
    pool_manifest.write_text(json.dumps(modified))
    with pytest.raises(ValueError, match="resume checkpoint"):
        train(
            seed=0,
            checkpoint=tmp_path / "run/checkpoints/latest.zip",
            output=tmp_path / "run",
            opponent_pool=pool_manifest,
            mixture={"elimination_3v3": 1.0},
            settings=replace(settings, steps=12),
            resume=True,
        )
