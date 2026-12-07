"""Configuration contracts and a tiny library-only masked PPO smoke test."""

import json
from dataclasses import replace

import pytest

from rl.config import (
    EVALUATION_ACTION_LIMIT,
    AgentConfig,
    contract_versions,
    contracts_compatible_for_reward_upgrade,
    validate_seed,
)


def test_config_round_trip_and_contract_versions() -> None:
    config = AgentConfig()
    assert AgentConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config
    assert contract_versions() == {
        "config": 2,
        "observation": 3,
        "action": 1,
        "reward": 3,
    }
    assert EVALUATION_ACTION_LIMIT == 1_000
    historical = {**contract_versions(), "reward": 2}
    assert contracts_compatible_for_reward_upgrade(historical, contract_versions())
    assert not contracts_compatible_for_reward_upgrade(
        {**historical, "action": 0}, contract_versions()
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"version": 3},
        {"gamma": 0},
        {"gamma": float("nan")},
        {"gamma": 0.98},
        {"shaping_weight": -1},
        {"reward_preset": "unknown"},
        {"batch_size": 63},
        {"n_envs": True},
        {"hidden_sizes": ()},
    ],
)
def test_bad_configs_are_rejected(changes) -> None:
    with pytest.raises(ValueError):
        replace(AgentConfig(), **changes)


@pytest.mark.parametrize("seed", [-1, True, 2**32, 0.5])
def test_bad_seeds_are_rejected(seed) -> None:
    with pytest.raises(ValueError):
        validate_seed(seed)


def test_library_maskable_ppo_updates_on_cpu() -> None:
    torch = pytest.importorskip("torch")
    contrib = pytest.importorskip("sb3_contrib")
    from sb3_contrib.common.envs import InvalidActionEnvDiscrete

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    env = InvalidActionEnvDiscrete(dim=8, n_invalid_actions=4)
    try:
        model = contrib.MaskablePPO(
            "MlpPolicy",
            env,
            device="cpu",
            seed=0,
            n_steps=16,
            batch_size=8,
            n_epochs=1,
            policy_kwargs={"net_arch": [16]},
        )
        before = [value.detach().clone() for value in model.policy.parameters()]
        model.learn(total_timesteps=32)
        assert model.device.type == "cpu"
        assert any(
            not torch.equal(a, b) for a, b in zip(before, model.policy.parameters())
        )
        assert all(torch.isfinite(value).all() for value in model.policy.parameters())
    finally:
        env.close()
        torch.set_num_threads(previous_threads)
