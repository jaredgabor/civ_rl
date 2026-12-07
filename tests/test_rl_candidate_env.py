"""Candidate-index environment lifecycle, padding, and exact typed transitions."""

import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from engine.scenarios import InitialSiegeScenario
from engine.traces import INITIAL_VICTORY_TRACE
from rl.actions import encode_action
from rl.candidate_env import CandidateCivSiegeEnv
from rl.candidates import DEFAULT_CANDIDATE_CAPACITY, action_key
from rl.env import CivSiegeEnv


def index_for(env: CandidateCivSiegeEnv, action) -> int:
    return env.candidate_snapshot.actions.index(action)


def test_reset_returns_fresh_padded_dict_and_exact_mask() -> None:
    env = CandidateCivSiegeEnv()
    observation, info = env.reset(seed=7)
    assert env.observation_space.contains(observation)
    assert env.action_space.n == DEFAULT_CANDIDATE_CAPACITY
    count = env.candidate_snapshot.candidate_count
    assert count == len(env.game.legal_actions())
    assert observation["state"].shape == (193,)
    assert observation["candidate_features"].shape == (256, 42)
    assert observation["candidate_keys"].shape == (256, 7)
    assert observation["candidate_mask"].dtype == np.int8
    assert observation["candidate_mask"][:count].all()
    assert not observation["candidate_mask"][count:].any()
    assert (observation["candidate_keys"][count:] == -1).all()
    assert not observation["candidate_features"][count:].any()
    np.testing.assert_array_equal(env.action_masks(), observation["candidate_mask"])
    assert info["decision_digest"] == env.candidate_snapshot.decision_digest
    observation["candidate_features"][:] = 1
    observation2 = env._observation()
    assert not observation2["candidate_features"][count:].any()


def test_candidate_and_legacy_steps_match_by_typed_action() -> None:
    candidate = CandidateCivSiegeEnv()
    legacy = CivSiegeEnv()
    candidate.reset(seed=13)
    legacy.reset(seed=13)
    for typed in INITIAL_VICTORY_TRACE.actions:
        decision = candidate.candidate_snapshot
        candidate_result = candidate.step(index_for(candidate, typed))
        legacy_result = legacy.step(encode_action(typed))
        np.testing.assert_array_equal(candidate_result[0]["state"], legacy_result[0])
        assert candidate.game.snapshot() == legacy.game.snapshot()
        assert candidate_result[1:4] == legacy_result[1:4]
        assert candidate_result[4]["selected_action_key"] == action_key(typed)
        assert (
            candidate_result[4]["selected_decision_digest"] == decision.decision_digest
        )
    assert candidate_result[2]
    assert not candidate_result[0]["candidate_mask"].any()
    assert candidate.candidate_snapshot.candidate_count == 0


def test_invalid_and_stale_selections_preserve_everything() -> None:
    env = CandidateCivSiegeEnv()
    opening, _ = env.reset(seed=2)
    decision = env.candidate_snapshot
    before = env.game.snapshot()
    action_count = len(env.game.actions)
    result = env.step(decision.candidate_count)
    assert result[1:4] == (-1.0, False, False)
    assert result[4]["invalid_action"]
    assert env.game.snapshot() == before
    assert len(env.game.actions) == action_count
    assert env.candidate_snapshot is decision
    for name in opening:
        np.testing.assert_array_equal(result[0][name], opening[name])
    with pytest.raises(ValueError, match="stale"):
        env.checked_step("0" * 64, 0)
    assert env.game.snapshot() == before
    assert env.candidate_snapshot is decision
    for invalid in (True, 1.5, "0"):
        with pytest.raises(ValueError, match="integer"):
            env.step(invalid)  # type: ignore[arg-type]
        assert env.game.snapshot() == before


def test_capacity_overflow_is_explicit_and_does_not_truncate() -> None:
    env = CandidateCivSiegeEnv(candidate_capacity=1)
    with pytest.raises(ValueError, match="exceeds configured capacity"):
        env.reset(seed=0)
    assert not env._ready
    assert env._candidate_snapshot is None


def test_reset_failure_preserves_installed_decision() -> None:
    env = CandidateCivSiegeEnv()
    env.reset(seed=0)
    before_game = env.game
    before_decision = env.candidate_snapshot
    with pytest.raises(ValueError, match="no reset options"):
        env.reset(options={"layout_id": "bad"})
    assert env.game is before_game
    assert env.candidate_snapshot is before_decision


def test_vector_auto_reset_preserves_terminal_decision_metadata() -> None:
    raw = CandidateCivSiegeEnv(scenario=InitialSiegeScenario())
    vec = DummyVecEnv([lambda: raw])
    vec.reset()
    final_info = None
    for typed in INITIAL_VICTORY_TRACE.actions:
        _, _, dones, infos = vec.step(np.asarray([index_for(raw, typed)]))
        final_info = infos[0]
    assert dones[0]
    assert final_info is not None
    assert final_info["selected_action_key"] == action_key(
        INITIAL_VICTORY_TRACE.actions[-1]
    )
    assert final_info["candidate_count"] == 0
    assert not final_info["terminal_observation"]["candidate_mask"].any()
    assert raw.candidate_snapshot.candidate_count > 0  # Auto-reset opening.
