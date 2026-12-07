"""EA05 MaskablePPO, factory, persistence, and replay integration."""

import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableDictRolloutBuffer

from engine.traces import INITIAL_VICTORY_TRACE
from rl.baselines import ModelPolicy
from rl.config import AgentConfig
from rl.entity_env import EntityCivSiegeEnv, entity_contract_versions
from rl.entity_network import EXPECTED_ENTITY_PARAMETER_COUNT
from rl.entity_observation import entity_action_key
from rl.entity_policy import EntityAttentionActorCriticPolicy
from rl.evaluate import evaluate
from rl.model import (
    ENTITY_ATTENTION_SCORER,
    make_environment,
    make_model,
    model_identity_from_manifest,
    model_metadata,
    parameter_count,
)
from rl.placement_evaluate import audit_candidate_sidecar
from rl.train import _resume_parent

SMOKE = replace(AgentConfig(), n_envs=1, n_steps=4, batch_size=4, n_epochs=1)


def make_direct_model():
    env = EntityCivSiegeEnv()
    model = MaskablePPO(
        EntityAttentionActorCriticPolicy,
        env,
        n_steps=4,
        batch_size=4,
        n_epochs=1,
        seed=3,
        device="cpu",
    )
    return env, model


def test_entity_policy_paths_share_old_log_probability_and_masks() -> None:
    env, model = make_direct_model()
    observation, _ = env.reset(seed=8)
    tensors, _ = model.policy.obs_to_tensor(observation)
    masks = env.action_masks()[None]
    actions, values, old_log_prob = model.policy(
        tensors, deterministic=True, action_masks=masks
    )
    distribution = model.policy.get_distribution(tensors, action_masks=masks)
    torch.testing.assert_close(old_log_prob, distribution.log_prob(actions))
    evaluated_values, new_log_prob, entropy = model.policy.evaluate_actions(
        tensors, actions, action_masks=torch.as_tensor(masks)
    )
    torch.testing.assert_close(values, evaluated_values)
    torch.testing.assert_close(old_log_prob, new_log_prob)
    assert entropy is not None and torch.isfinite(entropy).all()
    wrong = masks.copy()
    wrong[0, 0] = ~wrong[0, 0]
    with pytest.raises(ValueError, match="differs"):
        model.policy.get_distribution(tensors, action_masks=wrong)

    terminal = {name: value.clone() for name, value in tensors.items()}
    terminal["candidate_mask"][:] = 0
    assert torch.isfinite(model.policy.predict_values(terminal)).all()
    with pytest.raises(ValueError, match="empty"):
        model.policy.get_distribution(terminal)


def test_factory_rollout_preserves_raw_dict_and_updates() -> None:
    env = make_environment(ENTITY_ATTENTION_SCORER, config=SMOKE)
    model = make_model(ENTITY_ATTENTION_SCORER, env, config=SMOKE, seed=9)
    assert parameter_count(model) == EXPECTED_ENTITY_PARAMETER_COUNT
    before = [parameter.detach().clone() for parameter in model.policy.parameters()]
    model.learn(total_timesteps=4)
    assert isinstance(model.rollout_buffer, MaskableDictRolloutBuffer)
    observations = model.rollout_buffer.observations
    np.testing.assert_array_equal(
        observations["candidate_mask"].astype(bool),
        model.rollout_buffer.action_masks.astype(bool),
    )
    assert {"tile_features", "unit_features", "candidate_refs"} <= set(observations)
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, model.policy.parameters(), strict=True)
    )
    assert all(
        torch.isfinite(parameter).all() for parameter in model.policy.parameters()
    )


def test_entity_checkpoint_fresh_reload_resume_validation_and_metadata(
    tmp_path,
) -> None:
    env = make_environment(ENTITY_ATTENTION_SCORER, config=SMOKE)
    model = make_model(ENTITY_ATTENTION_SCORER, env, config=SMOKE, seed=17)
    model.learn(total_timesteps=4)
    observation, _ = env.reset(seed=17)
    action_before, _ = model.predict(
        observation, action_masks=env.action_masks(), deterministic=True
    )
    run = tmp_path / "run"
    checkpoints = run / "checkpoints"
    checkpoints.mkdir(parents=True)
    latest = checkpoints / "latest.zip"
    selected = checkpoints / "selected.zip"
    model.save(latest)
    model.save(selected)
    metadata = model_metadata(ENTITY_ATTENTION_SCORER, model=model)
    manifest = {
        "status": "complete",
        "version": 4,
        "seed": 17,
        "fixed_opening_protocol": None,
        "contract_versions": entity_contract_versions(),
        "config": SMOKE.to_dict(),
        "validation_seeds": [30_000],
        "environment_spec": env.environment.to_dict(),
        "validation_case_digests": None,
        "model": metadata,
    }
    (run / "manifest.json").write_text(json.dumps(manifest))
    (run / "selection.json").write_text(json.dumps({"score": [0, 0, 0]}))

    loaded = ModelPolicy.load(latest)
    assert loaded.model_family == ENTITY_ATTENTION_SCORER
    assert loaded.model.policy.optimizer.state
    loaded_env = make_environment(ENTITY_ATTENTION_SCORER, config=SMOKE)
    loaded_observation, _ = loaded_env.reset(seed=17)
    action_after, _ = loaded.model.predict(
        loaded_observation,
        action_masks=loaded_env.action_masks(),
        deterministic=True,
    )
    assert np.asarray(action_before).item() == np.asarray(action_after).item()
    parent, score = _resume_parent(
        latest,
        seed=17,
        config=SMOKE,
        validation_seeds=(30_000,),
        model_family=ENTITY_ATTENTION_SCORER,
    )
    assert parent["model"] == metadata and score == (0, 0, 0)
    fresh = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from rl.baselines import ModelPolicy; "
                f"p=ModelPolicy.load({str(latest)!r}); "
                "assert p.model_family == 'entity_attention_scorer'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fresh.returncode == 0, fresh.stdout + fresh.stderr
    broken = json.loads(json.dumps(manifest))
    broken["model"]["token_capacity"] -= 1
    with pytest.raises(ValueError, match="incompatible"):
        model_identity_from_manifest(broken)


def test_entity_evaluation_sidecar_rebuilds_exact_decisions() -> None:
    class TracePolicy:
        label = "trace"
        model_family = ENTITY_ATTENTION_SCORER
        candidate_capacity = 256
        config = AgentConfig()

        def choose(self, observation, mask, *, step, deterministic, rng):
            expected = np.asarray(
                entity_action_key(INITIAL_VICTORY_TRACE.actions[step])
            )
            matches = np.all(observation["candidate_keys"] == expected, axis=1)
            return int(np.flatnonzero(matches & mask)[0])

    policy = TracePolicy()
    report = evaluate(
        policy,
        sampling_seeds=(31_000,),
        deterministic=True,
        model_family=ENTITY_ATTENTION_SCORER,
    )
    key = next(iter(report.replays))
    sidecar = report.sidecars[key]
    assert sidecar["candidate_capacity"] == 256
    audit_candidate_sidecar(report.replays[key], sidecar)
