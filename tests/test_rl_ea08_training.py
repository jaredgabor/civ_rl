"""Split, reporting, and curriculum guards for EA08 training."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sb3_contrib")

from engine.actions import Move
from rl.candidates import END_TURN_CODE
from rl.config import AgentConfig
from rl.ea08_evaluate import (
    build_cases,
    evaluate_suite,
    selection_score,
)
from rl.ea08_evaluate import main as evaluate_main
from rl.ea08_scenario_suite import CaseRequest, generate_suite, validate_suite
from rl.entity_env import EntityCivSiegeEnv
from rl.entity_observation import entity_action_key
from rl.environment_spec import ACCEPTED_EA08_SUITE_DIGEST, EA08Suite, EnvironmentSpec
from rl.model import (
    ENTITY_ATTENTION_SCORER,
    make_environment,
    make_model,
    model_contract_versions,
    model_metadata,
)
from rl.train import _logged_action_kind, _transfer_parent


@pytest.fixture(scope="module")
def ea08_suite() -> EA08Suite:
    requests = (
        CaseRequest("train", "training", 5, 5, 2),
        CaseRequest("train", "training", 6, 6, 3),
        CaseRequest("validation", "layout_generalization", 6, 6, 3),
        CaseRequest("validation", "size_interpolation", 5, 7, 2),
        CaseRequest("test", "board_extrapolation", 9, 9, 3),
        CaseRequest("test", "roster_extrapolation", 6, 6, 8),
        CaseRequest("test", "joint_extrapolation", 9, 9, 8),
    )
    payload, _, _ = generate_suite(seed=808, requests=requests)
    return EA08Suite(
        path=Path("fixture-suite.json"),
        digest=ACCEPTED_EA08_SUITE_DIGEST,
        scenarios=validate_suite(payload),
    )


def test_training_sampler_never_reads_validation_or_test(ea08_suite) -> None:
    env = EntityCivSiegeEnv(
        environment=EnvironmentSpec.ea08_train_pool(), ea08_suite=ea08_suite
    )
    train_ids = {row.scenario_id for row in ea08_suite.for_split("train")}
    forbidden_ids = {
        row.scenario_id
        for split in ("validation", "test")
        for row in ea08_suite.for_split(split)
    }
    try:
        seen = set()
        for seed in range(40):
            observation, info = env.reset(seed=seed)
            assert env.observation_space.contains(observation)
            assert info["split"] in ("canonical", "train")
            if info["split"] == "train":
                seen.add(info["layout_id"])
                assert info["layout_id"] in train_ids
            assert info["layout_id"] not in forbidden_ids
        assert seen == train_ids
    finally:
        env.close()


def test_episode_logging_decodes_moves_beyond_the_legacy_6x6_board() -> None:
    info = {
        "selected_action_key": list(entity_action_key(Move(0, (7, 6)))),
        "action_id": None,
    }
    assert _logged_action_kind(info, ENTITY_ATTENTION_SCORER) == "move"


def test_fixed_environment_enforces_its_declared_split(ea08_suite) -> None:
    validation = ea08_suite.for_split("validation")[0]
    test = ea08_suite.for_split("test")[0]
    env = EntityCivSiegeEnv(
        environment=EnvironmentSpec.ea08_fixed("validation"), ea08_suite=ea08_suite
    )
    try:
        _, info = env.reset(
            seed=11,
            options={"scenario_id": validation.scenario_id, "engine_seed": 12},
        )
        digest = env.candidate_snapshot.decision_digest
        assert info["split"] == "validation"
        assert info["ea08_category"] == validation.category
        with pytest.raises(ValueError, match="absent"):
            env.reset(seed=13, options={"scenario_id": test.scenario_id})
        assert env.candidate_snapshot.decision_digest == digest
    finally:
        env.close()


class EndTurnPolicy:
    label = "end-turn-fixture"
    config = AgentConfig()
    model_family = ENTITY_ATTENTION_SCORER
    candidate_capacity = 256
    checkpoint_identity = "fixture-checkpoint"

    def choose(self, observation, mask, **_) -> int:
        matches = np.flatnonzero(
            mask & (observation["candidate_keys"][:, 0] == END_TURN_CODE)
        )
        assert len(matches) == 1
        return int(matches[0])


def test_validation_reporting_is_stratified_and_test_is_sealed(ea08_suite) -> None:
    report = evaluate_suite(EndTurnPolicy(), ea08_suite)
    assert report.split == "validation"
    assert set(report.summary["category"]) == {
        "layout_generalization",
        "size_interpolation",
    }
    assert set(report.summary["board"]) == {"5x7", "6x6"}
    assert set(report.summary["roster_size"]) == {"2", "3"}
    assert report.summary["overall"]["deterministic"]["episodes"] == 2
    assert report.summary["overall"]["stochastic"]["episodes"] == 2
    assert report.summary["overall"]["stochastic"]["invalid_actions"] == 0

    canonical = {
        "deterministic": {"capture_rate": 1.0},
        "stochastic": {"capture_rate": 0.9},
    }
    assert len(selection_score(report, canonical)) == 7
    with pytest.raises(ValueError, match="validation only"):
        selection_score(replace(report, split="test"), canonical)
    with pytest.raises(ValueError, match="authorization"):
        evaluate_suite(EndTurnPolicy(), ea08_suite, split="test")
    with pytest.raises(ValueError, match="validation or test"):
        build_cases(ea08_suite, "train")


def test_final_test_cli_requires_explicit_selected_checkpoint(tmp_path) -> None:
    checkpoint = tmp_path / "latest.zip"
    checkpoint.write_bytes(b"not-loaded-because-the-protocol-rejects-it-first")
    arguments = [
        "--checkpoint",
        str(checkpoint),
        "--suite",
        str(tmp_path / "suite.json"),
        "--split",
        "test",
        "--output",
        str(tmp_path / "report"),
    ]
    with pytest.raises(SystemExit) as missing_flag:
        evaluate_main(arguments)
    assert missing_flag.value.code == 2
    with pytest.raises(SystemExit) as wrong_checkpoint:
        evaluate_main([*arguments, "--final-test"])
    assert wrong_checkpoint.value.code == 2


def test_ea07_to_ea08_transfer_is_explicit_and_seed_independent(
    monkeypatch, tmp_path
) -> None:
    config = replace(
        AgentConfig(), n_envs=1, n_steps=4, batch_size=4, n_epochs=1, torch_threads=1
    )
    source = tmp_path / "source"
    checkpoint_dir = source / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    checkpoint = checkpoint_dir / "selected.zip"
    env = make_environment(ENTITY_ATTENTION_SCORER, config=config)
    try:
        model = make_model(ENTITY_ATTENTION_SCORER, env, config=config, seed=0)
        model.save(checkpoint)
    finally:
        env.close()
    contracts = model_contract_versions(ENTITY_ATTENTION_SCORER)
    contracts["reward"] = 2
    (source / "manifest.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "stage": "ea07-entity-attention-open-placement",
                "seed": 0,
                "config": config.to_dict(),
                "model": model_metadata(ENTITY_ATTENTION_SCORER, model=model),
                "environment_spec": EnvironmentSpec.train_pool().to_dict(),
                "suite_digests": {
                    "placement": EnvironmentSpec.train_pool().suite_digest,
                    "terrain": None,
                },
                "contract_versions": contracts,
            }
        )
    )
    (source / "selection.json").write_text(json.dumps({"step": 0}))
    monkeypatch.setattr("rl.train.EA08_SOURCE_STEP", 0)
    monkeypatch.setattr(
        "rl.train.EA08_SOURCE_SHA256",
        hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    )

    parent, step, state, receipt, kind = _transfer_parent(
        checkpoint,
        None,
        seed=1,
        config=config,
        environment=EnvironmentSpec.ea08_train_pool(),
        validation_case_digests={
            "layout_generalization": "layout-fixture",
            "size_interpolation": "size-fixture",
        },
        model_family=ENTITY_ATTENTION_SCORER,
        candidate_capacity=256,
    )
    assert parent["stage"] == "ea07-entity-attention-open-placement"
    assert step == 0
    assert state["optimizer_updates"] == 0
    assert receipt is None
    assert kind == "ea07-to-ea08"
