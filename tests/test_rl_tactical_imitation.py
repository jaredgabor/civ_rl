"""Witness coverage and masked supervised-learning smoke checks."""

import hashlib
import json

import pytest

from rl.config import AgentConfig
from rl.entity_env import entity_contract_versions
from rl.rewards import reward_parameters
from rl.tactical_defender_train import _source
from rl.tactical_imitation import (
    DECISION_WEIGHTS,
    POST_KILL_WEIGHTS,
    TACTIC_WEIGHTS,
    decision_rows,
    decision_warmup,
    demonstration_rows,
    post_kill_rows,
    supervised_warmup,
)
from rl.tactical_scenarios import generate_tactical_suite
from rl.tactical_warmup_train import (
    _gate,
    _post_kill_gate,
    _post_kill_source,
    _score,
)
from rl.tactical_witnesses import build_witnesses, load_witnesses


def test_witnesses_cover_every_training_case_and_both_defender_scripts(
    tmp_path,
) -> None:
    suite = generate_tactical_suite(33)
    result = build_witnesses(suite)
    assert len(result["cases"]) == len(suite.for_split("train"))
    assert all(
        row["verified_policies"] == ["aggressive", "heal_until_full"]
        for row in result["cases"]
        if row["tactic"] == "concentrate_defender"
    )
    path = tmp_path / "witnesses.json"
    path.write_text(json.dumps(result))
    assert len(load_witnesses(path, suite)) == len(suite.for_split("train"))
    rows = demonstration_rows(suite, path, AgentConfig(reward_preset="turn-tactics-v1"))
    assert set(rows) == set(TACTIC_WEIGHTS)
    assert all(rows.values())
    for examples in rows.values():
        for observation, action in examples:
            assert observation["candidate_mask"][action]
    modified = dict(result)
    modified["digest"] = "0" * 64
    path.write_text(json.dumps(modified))
    with pytest.raises(ValueError, match="differ"):
        load_witnesses(path, suite)


def test_supervised_warmup_rejects_invalid_settings() -> None:
    with pytest.raises(ValueError, match="invalid supervised"):
        supervised_warmup(
            object(),
            {},
            updates=-1,
            batch_size=4,
            learning_rate=3e-5,
            seed=0,
            max_grad_norm=0.5,
        )


def test_decision_rows_balance_critical_states_and_verify_alternatives(
    tmp_path,
) -> None:
    suite = generate_tactical_suite(33)
    path = tmp_path / "witnesses.json"
    path.write_text(json.dumps(build_witnesses(suite)))
    rows = decision_rows(suite, path, AgentConfig(reward_preset="turn-tactics-v1"))
    assert set(rows) == set(DECISION_WEIGHTS)
    assert len(rows["opening"]) == 6
    assert len(rows["follow_up"]) >= 6
    assert len(rows["completion"]) > len(rows["opening"])
    assert any(len(row.actions) == 2 for row in rows["opening"])
    for category in ("opening", "follow_up"):
        for row in rows[category]:
            assert row.actions
            assert all(
                row.observation["candidate_mask"][index] for index in row.actions
            )


def test_decision_gate_checks_both_scripts_and_retention() -> None:
    counts = {
        name: {"deterministic": 20, "stochastic": 20}
        for name in (
            "heal",
            "finish",
            "concentrate_city",
            "concentrate_defender:aggressive",
            "concentrate_defender:heal_until_full",
        )
    }
    decisions = {"deterministic": {"opening": 19, "follow_up": 38}}
    assert _gate(counts, decisions)
    assert _score(counts, decisions)[0] == 1
    counts["heal"]["stochastic"] = 18
    assert not _gate(counts, decisions)
    counts["heal"]["stochastic"] = 20
    counts["concentrate_defender:heal_until_full"]["deterministic"] = 14
    assert not _gate(counts, decisions)
    counts["concentrate_defender:heal_until_full"]["deterministic"] = 20
    decisions["deterministic"]["opening"] = 18
    assert not _gate(counts, decisions)


def test_decision_warmup_rejects_invalid_settings() -> None:
    with pytest.raises(ValueError, match="invalid decision"):
        decision_warmup(
            object(),
            {},
            updates=0,
            eval_every=64,
            batch_size=64,
            learning_rate=3e-5,
            seed=0,
            max_grad_norm=0.5,
            on_evaluate=lambda *_: False,
        )


def test_post_kill_rows_separate_recovery_from_city_attacks(tmp_path) -> None:
    suite = generate_tactical_suite(33)
    path = tmp_path / "witnesses.json"
    path.write_text(json.dumps(build_witnesses(suite)))
    rows = post_kill_rows(suite, path, AgentConfig(reward_preset="turn-tactics-v1"))
    assert set(rows) == set(POST_KILL_WEIGHTS)
    assert len(rows["opening"]) == 6
    assert len(rows["ready_attack"]) == 6
    assert len(rows["city_attack"]) == 30
    assert len(rows["recover"]) > len(rows["assault_pause"]) > 0
    assert (
        sum(
            len(rows[name])
            for name in ("recover", "ready_attack", "city_attack", "assault_pause")
        )
        == 120
    )
    for examples in rows.values():
        assert all(
            row.observation["candidate_mask"][row.actions[0]] for row in examples
        )


def test_post_kill_source_accepts_selected_review_checkpoint(tmp_path) -> None:
    suite = generate_tactical_suite(33)
    witnesses = tmp_path / "witnesses.json"
    payload = build_witnesses(suite)
    witnesses.write_text(json.dumps(payload))
    checkpoint = tmp_path / "checkpoints" / "selected.zip"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"selected")
    config = AgentConfig(reward_preset="turn-tactics-v1")
    manifest = {
        "stage": "tactical-decision-warmup",
        "status": "needs_review",
        "seed": 1,
        "suite_digest": suite.digest,
        "witness_digest": payload["digest"],
        "selected_checkpoint_sha256": hashlib.sha256(
            checkpoint.read_bytes()
        ).hexdigest(),
        "config": config.to_dict(),
        "reward_parameters": reward_parameters(config),
        "contract_versions": entity_contract_versions(),
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    assert _post_kill_source(checkpoint, suite, witnesses, 1)[0] == config
    manifest["selected_checkpoint_sha256"] = "wrong"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="selected decision warm-up"):
        _post_kill_source(checkpoint, suite, witnesses, 1)


def test_post_kill_gate_requires_recovery_and_assault_transitions() -> None:
    counts = {
        name: {"deterministic": 20, "stochastic": 20}
        for name in (
            "heal",
            "finish",
            "concentrate_city",
            "concentrate_defender:aggressive",
            "concentrate_defender:heal_until_full",
        )
    }
    decisions = {"deterministic": {"opening": 20, "follow_up": 40}}
    continuation = {
        "deterministic": {
            "recover": 20,
            "ready_attack": 20,
            "second_city_attack": 20,
        }
    }
    assert _post_kill_gate(counts, decisions, continuation)
    continuation["deterministic"]["ready_attack"] = 18
    assert not _post_kill_gate(counts, decisions, continuation)


@pytest.mark.parametrize(
    "stage", ["tactical-decision-warmup", "tactical-postkill-warmup"]
)
def test_gated_warmup_checkpoint_is_accepted_for_ppo_handoff(tmp_path, stage) -> None:
    suite = generate_tactical_suite(33)
    checkpoint = tmp_path / "checkpoints" / "selected.zip"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"checkpoint")
    config = AgentConfig(reward_preset="turn-tactics-v1")
    manifest = {
        "stage": stage,
        "status": "ready_for_ppo_probe",
        "seed": 1,
        "suite_digest": suite.digest,
        "selected_checkpoint_sha256": hashlib.sha256(
            checkpoint.read_bytes()
        ).hexdigest(),
        "config": config.to_dict(),
        "reward_parameters": reward_parameters(config),
        "contract_versions": entity_contract_versions(),
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    assert _source(checkpoint, suite, 1) == config
    manifest["status"] = "needs_review"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="gated warm-up"):
        _source(checkpoint, suite, 1)
