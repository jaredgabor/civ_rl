"""Outcome preferences and discount accounting for both reward presets."""

from dataclasses import replace

import numpy as np
import pytest

from engine.actions import Move
from engine.scenarios import make_initial_siege
from engine.types import Outcome
from rl.actions import END_TURN_ID, encode_action
from rl.config import AgentConfig
from rl.env import CivSiegeEnv
from rl.observation import encode_observation
from rl.rewards import reward_parameters, terminal_score, transition_reward


def terminal(*, outcome: Outcome, turn: int = 20, city_hp: int = 100):
    base = make_initial_siege().snapshot()
    return replace(
        base,
        turn=turn,
        cities=(replace(base.cities[0], hp=city_hp),),
        outcome=outcome,
    )


def test_outcome_priority_and_deadline_damage() -> None:
    config = AgentConfig()
    for hp in (100, 75, 20, 0):
        timeout = terminal(outcome=Outcome.TURN_LIMIT, city_hp=hp)
        expected = -1 + 0.25 * (1 - hp / 100)
        assert terminal_score(timeout, 20, config) == pytest.approx(expected)
        assert expected < terminal_score(
            terminal(outcome=Outcome.CITY_CAPTURED), 140, config
        )
    assert (
        terminal_score(terminal(outcome=Outcome.ATTACKERS_DESTROYED), 1, config) == -1
    )


def test_capture_reward_uses_turn_but_not_action_count() -> None:
    config = AgentConfig()
    for turn in range(1, 20):
        early = terminal_score(
            terminal(outcome=Outcome.CITY_CAPTURED, turn=turn), 140, config
        )
        late = terminal_score(
            terminal(outcome=Outcome.CITY_CAPTURED, turn=turn + 1), 1, config
        )
        assert early > late
        quick = terminal_score(
            terminal(outcome=Outcome.CITY_CAPTURED, turn=turn), 20, config
        )
        slow = terminal_score(
            terminal(outcome=Outcome.CITY_CAPTURED, turn=turn), 1_000, config
        )
        assert quick == slow
    assert "capture_action_bonus" not in reward_parameters(config)


@pytest.mark.parametrize("preset", ["legacy", "turn-damage-v2"])
def test_terminal_task_discount_and_legacy_control(preset: str) -> None:
    config = AgentConfig(reward_preset=preset)
    before = make_initial_siege().snapshot()
    after = terminal(outcome=Outcome.TURN_LIMIT)
    short = transition_reward(before, after, config, action_count=20)
    long = transition_reward(before, after, config, action_count=1_000)
    assert short.task == pytest.approx(-1 if preset == "legacy" else -(0.99**-19))
    assert long.task == pytest.approx(-1 if preset == "legacy" else -(0.99**-999))
    if preset == "legacy":
        assert 0.99**19 * short.task != pytest.approx(0.99**999 * long.task)
    else:
        assert 0.99**19 * short.task == pytest.approx(-1)
        assert 0.99**999 * long.task == pytest.approx(-1)


def test_deadline_uses_city_hp_after_healing() -> None:
    env = CivSiegeEnv()
    env.reset(seed=0)
    for _ in range(19):
        env.step(END_TURN_ID)
    env.game.state.cities.damage(0, 50)
    observation, _, done, _, info = env.step(END_TURN_ID)
    assert done and info["city_hp"] == 60
    assert info["outcome_score"] == pytest.approx(-0.9)
    assert observation[32] == pytest.approx(0.6)
    assert observation[35] == pytest.approx(20 / 140)


def test_action_count_input_and_invalid_request_do_not_change_counter() -> None:
    game = make_initial_siege()
    for count in (-1, True, 1.5):
        with pytest.raises(ValueError, match="action_count"):
            encode_observation(game.snapshot(), count)
    assert encode_observation(game.snapshot(), 141)[35] == 1.0
    assert encode_observation(game.snapshot(), 1_000)[35] == 1.0
    env = CivSiegeEnv()
    opening, _ = env.reset(seed=0)
    denied, _, _, _, info = env.step(0)
    assert info["invalid_action"] and info["action_count"] == 0
    np.testing.assert_array_equal(denied, opening)


def test_legacy_preset_keeps_raw_reward_but_shares_observation() -> None:
    config = AgentConfig(reward_preset="legacy")
    env = CivSiegeEnv(config=config)
    observation, _ = env.reset(seed=0)
    assert observation.shape == (193,)
    for _ in range(20):
        observation, reward, done, _, info = env.step(END_TURN_ID)
    assert done and reward == -1
    assert info["outcome_score"] == -1
    assert info["reward_compensation"] == 1
    assert observation[35] == pytest.approx(20 / 140)


def test_full_legal_timeout_paths_do_not_reward_delay() -> None:
    returns = []
    for use_all_movement in (False, True):
        env = CivSiegeEnv()
        env.reset(seed=0)
        discounted = 0.0
        count = 0
        for _ in range(20):
            if use_all_movement:
                for unit_id in range(3):
                    for _ in range(2):
                        move = next(
                            action
                            for action in env.game.legal_actions()
                            if isinstance(action, Move) and action.unit_id == unit_id
                        )
                        _, reward, done, _, _ = env.step(encode_action(move))
                        assert not done
                        discounted += env.config.gamma**count * reward
                        count += 1
            _, reward, done, _, info = env.step(END_TURN_ID)
            discounted += env.config.gamma**count * reward
            count += 1
        assert done and info["city_hp"] == 100
        assert count == (140 if use_all_movement else 20)
        returns.append(discounted)
    assert returns == pytest.approx([-1, -1])
