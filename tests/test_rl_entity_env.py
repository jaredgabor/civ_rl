"""Entity environment lifecycle and raw rollout observations."""

import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from engine.scenarios import InitialSiegeScenario
from engine.traces import INITIAL_VICTORY_TRACE
from rl.entity_env import EntityCivSiegeEnv, entity_contract_versions


def index_for(env: EntityCivSiegeEnv, action) -> int:
    return env.candidate_snapshot.actions.index(action)


def test_entity_reset_is_complete_fresh_and_matches_masks() -> None:
    env = EntityCivSiegeEnv()
    observation, info = env.reset(seed=7)
    assert env.observation_space.contains(observation)
    assert set(observation) == set(env.observation_space.spaces)
    count = env.candidate_snapshot.candidate_count
    assert observation["tile_mask"].sum() == 36
    assert observation["unit_mask"].sum() == 3
    assert observation["city_mask"].sum() == 1
    assert observation["candidate_mask"].sum() == count
    assert (observation["candidate_refs"][count:] == -1).all()
    np.testing.assert_array_equal(observation["candidate_mask"], env.action_masks())
    assert info["contract_versions"] == entity_contract_versions()
    observation["tile_features"][:] = 0.5
    observation["candidate_refs"][:] = 0
    fresh = env._observation()
    assert not np.array_equal(observation["tile_features"], fresh["tile_features"])
    assert (fresh["candidate_refs"][count:] == -1).all()


def test_entity_typed_transitions_and_invalid_state_preservation() -> None:
    env = EntityCivSiegeEnv(scenario=InitialSiegeScenario())
    env.reset(seed=13)
    initial = env._observation()
    decision = env.candidate_snapshot
    before = env.game.snapshot()
    invalid = env.step(decision.candidate_count)
    assert invalid[1:4] == (-1.0, False, False)
    assert env.game.snapshot() == before
    assert env.candidate_snapshot is decision
    for name in initial:
        np.testing.assert_array_equal(invalid[0][name], initial[name])
    for typed in INITIAL_VICTORY_TRACE.actions:
        result = env.step(index_for(env, typed))
    assert result[2]
    assert result[0]["candidate_mask"].sum() == 0
    assert result[0]["tile_mask"].sum() == 36
    assert result[0]["city_mask"].sum() == 1


def test_vector_auto_reset_preserves_terminal_raw_entity_observation() -> None:
    raw = EntityCivSiegeEnv()
    vec = DummyVecEnv([lambda: raw])
    vec.reset()
    info = None
    for typed in INITIAL_VICTORY_TRACE.actions:
        _, _, dones, infos = vec.step(np.asarray([index_for(raw, typed)]))
        info = infos[0]
    assert dones[0] and info is not None
    terminal = info["terminal_observation"]
    assert terminal["candidate_mask"].sum() == 0
    assert terminal["tile_mask"].sum() == 36
    assert terminal["objective_ref"][0] >= 0
    assert raw.candidate_snapshot.candidate_count > 0


def test_entity_capacity_is_frozen_and_reset_failures_are_atomic() -> None:
    with pytest.raises(ValueError, match="256"):
        EntityCivSiegeEnv(candidate_capacity=128)
    env = EntityCivSiegeEnv()
    env.reset(seed=2)
    game, decision = env.game, env.candidate_snapshot
    with pytest.raises(ValueError, match="no reset options"):
        env.reset(options={"layout_id": "bad"})
    assert env.game is game
    assert env.candidate_snapshot is decision
