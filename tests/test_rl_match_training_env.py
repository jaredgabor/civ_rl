"""SP06 episode-level sampling and validation isolation."""

from __future__ import annotations

import math

import pytest

from engine.actions import EndTurn
from engine.types import Owner
from rl.match_scenarios import (
    DEFAULT_BANK,
    TERRAIN_BANK,
    TERRAIN_CONFIG,
    GeneratorConfig,
    load_validation_bank,
)
from rl.match_training_env import GeneratedMatchEnv, validate_mixture


@pytest.mark.parametrize(
    ("probability", "owner"), [(0.0, Owner.DEFENDER), (1.0, Owner.ATTACKER)]
)
def test_learner_seat_probability_extremes(probability, owner):
    env = GeneratedMatchEnv(
        GeneratorConfig.load(),
        run_seed=0,
        worker_rank=0,
        mixture={"elimination_3v3": 1.0},
        validation_fingerprints=frozenset(),
        attacker_probability=probability,
    )
    try:
        for _ in range(4):
            _, info = env.reset()
            assert info["learner_owner"] == int(owner)
    finally:
        env.close()


def test_generated_env_samples_both_seats_and_is_reproducible() -> None:
    config = GeneratorConfig.load()
    _, bank = load_validation_bank(DEFAULT_BANK, config)
    excluded = frozenset(case.fingerprint for case in bank)
    mixture = {"elimination_3v3": 0.5, "pursuit_3v1": 0.5}
    first = GeneratedMatchEnv(
        config,
        run_seed=7,
        worker_rank=0,
        mixture=mixture,
        validation_fingerprints=excluded,
    )
    second = GeneratedMatchEnv(
        config,
        run_seed=7,
        worker_rank=0,
        mixture=mixture,
        validation_fingerprints=excluded,
    )
    rows = []
    for index in range(20):
        observation, info = first.reset(seed=31 if index == 0 else None)
        _, twin = second.reset(seed=31 if index == 0 else None)
        assert first.observation_space.contains(observation)
        assert first.action_masks().any()
        assert info["fingerprint"] not in excluded
        assert (
            info["case_id"],
            info["learner_owner"],
            info["initiative"],
            info["script_style"],
        ) == (
            twin["case_id"],
            twin["learner_owner"],
            twin["initiative"],
            twin["script_style"],
        )
        rows.append(info)
    assert {row["family"] for row in rows} == set(mixture)
    assert {row["learner_owner"] for row in rows} == {int(owner) for owner in Owner}
    assert {row["initiative"] for row in rows} == {int(owner) for owner in Owner}


def test_mixture_rejects_unknown_or_unnormalized_weights() -> None:
    with pytest.raises(ValueError, match="sum"):
        validate_mixture({"elimination_3v3": 0.5})
    with pytest.raises(ValueError, match="known"):
        validate_mixture({"made-up": 1.0})


def test_terrain_training_stream_uses_terrain_and_stays_out_of_bank() -> None:
    config = GeneratorConfig.load(TERRAIN_CONFIG)
    _, bank = load_validation_bank(TERRAIN_BANK, config)
    excluded = frozenset(case.fingerprint for case in bank)
    env = GeneratedMatchEnv(
        config,
        run_seed=9,
        worker_rank=0,
        mixture={"elimination_3v3": 1.0},
        validation_fingerprints=excluded,
    )
    profiles = set()
    for _ in range(8):
        observation, info = env.reset()
        assert env.observation_space.contains(observation)
        assert info["fingerprint"] not in excluded
        profiles.add(env.case.terrain_profile)
    assert profiles == {"hills", "mountains", "rivers", "mixed"}


def test_generated_env_tracks_reward_components_across_episode() -> None:
    env = GeneratedMatchEnv(
        GeneratorConfig.load(),
        run_seed=11,
        worker_rank=0,
        mixture={"elimination_3v3": 1.0},
        validation_fingerprints=frozenset(),
        action_limit=30,
    )
    env.reset(seed=6)
    total = 0.0
    for _ in range(30):
        action = EndTurn(env.learner_owner)
        index = env.candidate_snapshot.actions.index(action)
        _, reward, terminated, truncated, info = env.step(index)
        total += reward
        if terminated or truncated:
            assert math.isclose(
                total, sum(info["episode_reward_components"].values()), abs_tol=1e-6
            )
            return
    pytest.fail("generated match did not reach its action guard")
