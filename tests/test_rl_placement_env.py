"""Step 1 environment selection, reset isolation, and unchanged action contract."""

from pathlib import Path

import numpy as np
import pytest

from rl.actions import ACTION_COUNT
from rl.env import CivSiegeEnv
from rl.environment_spec import (
    ACCEPTED_SUITE_DIGEST,
    MM06C_FINAL_PLACEMENT_SUITE_DIGEST,
    EnvironmentSpec,
    PlacementSuite,
)
from rl.observation import OBSERVATION_SIZE
from rl.placements import make_placement


@pytest.fixture
def suite() -> PlacementSuite:
    rows = (
        make_placement((2, 5), ((0, 3), (0, 4)), (0, 5), split="train"),
        make_placement((3, 2), ((5, 0), (5, 1)), (5, 2), split="train"),
        make_placement((2, 5), ((0, 3), (0, 4)), (0, 5), split="validation"),
    )
    return PlacementSuite(Path("fixture"), ACCEPTED_SUITE_DIGEST, rows)


def test_spec_codec_and_source_rejection(suite):
    for spec in (
        EnvironmentSpec(),
        EnvironmentSpec.fixed("final"),
        EnvironmentSpec.train_pool(),
    ):
        assert EnvironmentSpec.from_dict(spec.to_dict()) == spec
    with pytest.raises(ValueError):
        EnvironmentSpec.from_dict({"mode": "canonical"})
    with pytest.raises(ValueError):
        CivSiegeEnv(environment=EnvironmentSpec.train_pool())
    with pytest.raises(ValueError):
        CivSiegeEnv(suite=suite)
    final = EnvironmentSpec.fixed(
        "final", suite_digest=MM06C_FINAL_PLACEMENT_SUITE_DIGEST
    )
    assert EnvironmentSpec.from_dict(final.to_dict()) == final
    with pytest.raises(ValueError, match="training pool"):
        EnvironmentSpec(
            mode="train_pool",
            family=final.family,
            suite_digest=MM06C_FINAL_PLACEMENT_SUITE_DIGEST,
            split="train",
            canonical_probability=0.1,
        )


def test_seeded_pool_reproducible_independent_and_train_only(suite):
    spec = EnvironmentSpec.train_pool()
    first = CivSiegeEnv(environment=spec, suite=suite)
    second = CivSiegeEnv(environment=spec, suite=suite)
    assert first.observation_space.shape == (OBSERVATION_SIZE,)
    assert first.action_space.n == ACTION_COUNT
    trace = []
    for index in range(40):
        observation, info = first.reset(seed=32 if index == 0 else None)
        assert info["split"] in ("train", "canonical")
        assert info["suite_digest"] == ACCEPTED_SUITE_DIGEST
        assert first.action_masks().shape == (ACTION_COUNT,)
        trace.append((observation.copy(), info["layout_id"], info["engine_seed"]))
    assert any(item[1] == "canonical" for item in trace)
    for index, (expected, layout_id, engine_seed) in enumerate(trace):
        observed, info = second.reset(seed=32 if index == 0 else None)
        assert np.array_equal(expected, observed)
        assert (info["layout_id"], info["engine_seed"]) == (layout_id, engine_seed)
    second.reset(seed=32)
    assert second.game is not first.game
    first.close()
    second.close()


def test_fixed_case_and_invalid_reset_do_not_advance_stream_or_game(suite):
    spec = EnvironmentSpec.fixed("validation")
    row = suite.for_split("validation")[0]
    env = CivSiegeEnv(environment=spec, suite=suite)
    observation, info = env.reset(
        seed=7, options={"layout_id": row.layout_id, "engine_seed": 19}
    )
    assert info["layout_id"] == row.layout_id
    assert info["engine_seed"] == 19
    before = (env.game, env.game.snapshot(), env._engine_rng.bit_generator.state)
    for options in (
        {},
        {"layout_id": "missing"},
        {"layout_id": row.layout_id, "engine_seed": -1},
        {"layout_id": row.layout_id, "extra": 1},
    ):
        with pytest.raises(ValueError):
            env.reset(options=options)
        assert env.game is before[0]
        assert env.game.snapshot() == before[1]
        assert env._engine_rng.bit_generator.state == before[2]
    again, info_again = env.reset(
        seed=7, options={"layout_id": row.layout_id, "engine_seed": 19}
    )
    assert np.array_equal(observation, again) and info == info_again
    env.close()
