"""Environment checker, transition equivalence, and terminal/reward semantics."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("sb3_contrib")

from gymnasium.utils.env_checker import check_env as gym_check_env
from stable_baselines3.common.env_checker import check_env as sb3_check_env
from stable_baselines3.common.vec_env import DummyVecEnv

from engine.actions import MeleeAttack, Move
from engine.scenarios import make_initial_siege
from engine.traces import INITIAL_VICTORY_TRACE
from engine.types import Outcome, TargetKind
from rl.actions import END_TURN_ID, encode_action
from rl.config import AgentConfig
from rl.env import CivSiegeEnv
from rl.rewards import transition_reward


def test_gymnasium_and_sb3_checkers() -> None:
    env = CivSiegeEnv()
    gym_check_env(env, skip_render_check=True)
    sb3_check_env(env)
    env.close()


def test_script_matches_engine_every_transition_and_shaping_telescopes() -> None:
    env, reference = CivSiegeEnv(), make_initial_siege(seed=7)
    env.reset(seed=7)
    shaping_sum = 0
    discounted_task = 0
    for index, action in enumerate(INITIAL_VICTORY_TRACE.actions):
        assert env.action_masks()[encode_action(action)]
        expected_events = reference.apply(action)
        obs, reward, terminated, truncated, info = env.step(encode_action(action))
        assert env.observation_space.contains(obs)
        assert env.game.snapshot() == reference.snapshot()
        assert info["events"] == expected_events
        assert not truncated and not info["invalid_action"]
        assert reward == pytest.approx(info["task_reward"] + info["shaping_reward"])
        shaping_sum += env.config.gamma**index * info["shaping_reward"]
        discounted_task += env.config.gamma**index * info["task_reward"]
        assert obs[35] == pytest.approx((index + 1) / 140)
        assert terminated == (index == len(INITIAL_VICTORY_TRACE.actions) - 1)
        if index == 1:
            assert reward == pytest.approx(0.12375)
        if index == 10:
            assert obs[32:34].tolist() == [0, 1] and not terminated
    assert discounted_task == pytest.approx(info["outcome_score"])
    assert reward == pytest.approx(info["task_reward"] - 0.5)
    assert shaping_sum == pytest.approx(0, abs=1e-12)
    assert info["is_success"] and not env.action_masks().any()
    with pytest.raises(RuntimeError, match="terminated"):
        env.step(END_TURN_ID)


def test_invalid_request_leaves_all_engine_and_observation_state_unchanged() -> None:
    env = CivSiegeEnv()
    with pytest.raises(RuntimeError, match="reset"):
        env.step(END_TURN_ID)
    opening, _ = env.reset(seed=5)
    before = (env.game.snapshot(), env.game.actions, env.game.events)
    assert not env.action_masks()[0]
    obs, reward, terminated, truncated, info = env.step(np.int64(0))
    assert np.array_equal(obs, opening)
    assert (reward, terminated, truncated) == (-1, False, False)
    assert info["invalid_action"] and info["events"] == ()
    for bad in (True, -1, 115, 0.0):
        with pytest.raises(ValueError):
            env.step(bad)
    assert (env.game.snapshot(), env.game.actions, env.game.events) == before


def test_reset_is_reproducible_and_environments_are_independent() -> None:
    first, second = CivSiegeEnv(), CivSiegeEnv()
    initial, info = first.reset(seed=19)
    second.reset(seed=19)
    first.step(encode_action(Move(0, (3, 0))))
    assert second.game.actions == ()
    first_again, info_again = first.reset(seed=19)
    assert np.array_equal(initial, first_again) and info == info_again
    assert first.game.snapshot() == second.game.snapshot()
    first_again[:] = 0
    assert second.game.snapshot().units[0].hp == 100
    with pytest.raises(ValueError):
        first.reset(options={"scenario": "other"})


def test_turn20_is_terminal_loss_and_vec_reset_restores_legal_mask() -> None:
    env = CivSiegeEnv()
    env.reset(seed=0)
    for _ in range(20):
        obs, reward, terminated, truncated, info = env.step(END_TURN_ID)
    assert (terminated, truncated) == (True, False)
    assert obs[34] == 1 and info["outcome"] == "turn_limit"
    assert obs[35] == pytest.approx(20 / 140)
    assert env.config.gamma**19 * reward == pytest.approx(-1)
    assert not env.action_masks().any()
    vec = DummyVecEnv([CivSiegeEnv])
    vec.reset()
    for _ in range(20):
        _, _, dones, infos = vec.step([END_TURN_ID])
    assert dones[0] and not infos[0]["TimeLimit.truncated"]
    assert infos[0]["terminal_observation"][34] == 1
    assert infos[0]["terminal_observation"][35] == pytest.approx(20 / 140)
    assert vec.env_method("action_masks")[0].any()
    vec.close()


def test_internal_all_dead_fixture_maps_to_terminal_loss() -> None:
    # Unreachable with the normal surviving slinger, but test the outcome mapping.
    env = CivSiegeEnv()
    env.reset(seed=0)
    env.step(encode_action(Move(0, (3, 2))))
    env.game.state.units.kill(1)
    env.game.state.units.kill(2)
    env.game.state.units.damage(0, 99)
    _, _, terminated, truncated, info = env.step(
        encode_action(MeleeAttack(0, TargetKind.CITY, 0))
    )
    assert terminated and not truncated
    assert info["outcome_score"] == -1
    assert info["task_reward"] == pytest.approx(-(env.config.gamma**-1))
    assert info["outcome"] == Outcome.ATTACKERS_DESTROYED.value


def test_sparse_reward_and_healing_penalty() -> None:
    before = make_initial_siege().snapshot()
    damaged = replace(before, cities=(replace(before.cities[0], hp=50),))
    healed = replace(damaged, cities=(replace(damaged.cities[0], hp=60),))
    assert transition_reward(
        damaged, healed, AgentConfig(), action_count=1
    ).shaping == pytest.approx(-0.052)
    assert (
        transition_reward(
            before, damaged, AgentConfig(shaping_weight=0), action_count=1
        ).total
        == 0
    )
    final = replace(damaged, outcome=Outcome.TURN_LIMIT)
    assert transition_reward(
        damaged, final, AgentConfig(), action_count=20
    ).outcome_score == pytest.approx(-0.875)


def test_headless_render_returns_rgb_without_mutating_game() -> None:
    env = CivSiegeEnv(render_mode="rgb_array")
    env.reset(seed=0)
    before = env.game.snapshot()
    image = env.render()
    assert image.shape == (700, 1100, 3) and image.dtype == np.uint8
    assert env.game.snapshot() == before
    env.close()
