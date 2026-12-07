"""Step 2 observation planes, source mixture, and reset isolation."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from engine.game import Game
from engine.types import Terrain
from rl.env import CivSiegeEnv
from rl.environment_spec import (
    ACCEPTED_SUITE_DIGEST,
    ACCEPTED_TERRAIN_SUITE_DIGEST,
    CORE_TERRAIN_PROFILES,
    MM06_COMPARISON_TERRAIN_SUITE_DIGEST,
    EnvironmentSpec,
    PlacementSuite,
    TerrainSuite,
)
from rl.observation import (
    HILL_OFFSET,
    MOUNTAIN_OFFSET,
    OBSERVATION_V2_SIZE,
    OBSERVATION_V3_SIZE,
    RIVER_EDGE_INDEX,
    RIVER_EDGES,
    RIVER_OFFSET,
    encode_observation,
)
from rl.placements import make_placement
from rl.terrain_layouts import PROFILES, TerrainLayout


@pytest.fixture
def terrain_sources() -> tuple[PlacementSuite, TerrainSuite]:
    base = make_placement((4, 4), ((1, 3), (2, 3)), (2, 2), split="train")
    terrain = (
        (2, 3, 2, 2, 2, 2),
        (2, 2, 3, 2, 2, 2),
        (2, 2, 2, 2, 3, 2),
        (2, 2, 2, 3, 2, 2),
        (2, 2, 2, 2, 2, 2),
        (2, 2, 2, 2, 3, 2),
    )
    template = TerrainLayout(
        "fixture-hills",
        "train",
        base.layout_id,
        base.city,
        base.warriors,
        base.slinger,
        base.distance_stratum,
        base.direction_sector,
        base.city_location,
        base.edge_starts,
        "hills",
        terrain,
        (((0, 0), (0, 1)),),
        5,
        0,
        1,
        ("hills",),
    )
    layouts = tuple(
        replace(template, layout_id=f"fixture-{profile}", profile=profile)
        for profile in PROFILES
    )
    placement = PlacementSuite(Path("placement"), ACCEPTED_SUITE_DIGEST, (base,))
    terrain_suite = TerrainSuite(
        Path("terrain"),
        Path("placement"),
        ACCEPTED_TERRAIN_SUITE_DIGEST,
        ACCEPTED_SUITE_DIGEST,
        layouts,
    )
    return placement, terrain_suite


def test_v3_plane_offsets_and_frozen_river_order(terrain_sources) -> None:
    placement, terrain_suite = terrain_sources
    layout = terrain_suite.layouts[0]
    snapshot = Game(layout.scenario()).snapshot()
    observation = encode_observation(snapshot, 0)
    assert len(RIVER_EDGES) == 85
    assert RIVER_EDGES == tuple(sorted(RIVER_EDGES))
    assert observation.shape == (OBSERVATION_V3_SIZE,) == (193,)
    expected_hills = np.asarray(
        [cell == int(Terrain.HILLS) for row in snapshot.terrain for cell in row]
    )
    np.testing.assert_array_equal(
        observation[HILL_OFFSET:MOUNTAIN_OFFSET], expected_hills
    )
    assert not observation[MOUNTAIN_OFFSET:RIVER_OFFSET].any()
    river = tuple(sorted(snapshot.rivers[0]))
    assert observation[RIVER_OFFSET + RIVER_EDGE_INDEX[river]] == 1
    assert observation[RIVER_OFFSET:].sum() == 1

    open_snapshot = Game(placement.layouts[0].scenario()).snapshot()
    assert not encode_observation(open_snapshot, 0)[HILL_OFFSET:].any()
    assert encode_observation(open_snapshot, 0, version=2).shape == (
        OBSERVATION_V2_SIZE,
    )
    with pytest.raises(ValueError, match="original open maps"):
        encode_observation(snapshot, 0, version=2)


def test_terrain_pool_is_reproducible_train_only_and_richly_identified(
    terrain_sources,
) -> None:
    placement, terrain_suite = terrain_sources
    spec = EnvironmentSpec.terrain_train_pool()
    first = CivSiegeEnv(environment=spec, suite=placement, terrain_suite=terrain_suite)
    second = CivSiegeEnv(environment=spec, suite=placement, terrain_suite=terrain_suite)
    traces = []
    for index in range(120):
        observation, info = first.reset(seed=71 if index == 0 else None)
        assert info["split"] in ("train", "canonical")
        assert info["terrain_suite_digest"] == ACCEPTED_TERRAIN_SUITE_DIGEST
        assert info["placement_suite_digest"] == ACCEPTED_SUITE_DIGEST
        traces.append((observation, info))
    families = {info["scenario_family"] for _, info in traces}
    assert families == {
        "canonical",
        "open-siege-placement-v1",
        "terrain-siege-v1",
    }
    assert {
        info["terrain_profile"] for _, info in traces if info["terrain_profile"]
    } == set(PROFILES)
    for index, (expected, expected_info) in enumerate(traces):
        observed, info = second.reset(seed=71 if index == 0 else None)
        assert np.array_equal(observed, expected)
        assert info == expected_info


def test_mountain_pool_is_reproducible_and_never_samples_other_profiles(
    terrain_sources,
) -> None:
    placement, terrain_suite = terrain_sources
    spec = EnvironmentSpec.mountain_train_pool()
    assert EnvironmentSpec.from_dict(spec.to_dict()) == spec
    first = CivSiegeEnv(environment=spec, suite=placement, terrain_suite=terrain_suite)
    second = CivSiegeEnv(environment=spec, suite=placement, terrain_suite=terrain_suite)
    trace = []
    for index in range(80):
        observation, info = first.reset(seed=117 if index == 0 else None)
        assert info["split"] == "train"
        assert info["scenario_family"] == "terrain-siege-v1"
        assert info["terrain_profile"] == "mountains"
        trace.append((observation, info))
    for index, (expected_observation, expected_info) in enumerate(trace):
        observation, info = second.reset(seed=117 if index == 0 else None)
        assert np.array_equal(observation, expected_observation)
        assert info == expected_info
    with pytest.raises(ValueError, match="mountain pool"):
        replace(spec, terrain_probability=0.75)


def test_core_terrain_pool_rehearses_open_maps_and_excludes_mixed(
    terrain_sources,
) -> None:
    placement, terrain_suite = terrain_sources
    spec = EnvironmentSpec.core_terrain_train_pool()
    assert EnvironmentSpec.from_dict(spec.to_dict()) == spec
    first = CivSiegeEnv(environment=spec, suite=placement, terrain_suite=terrain_suite)
    second = CivSiegeEnv(environment=spec, suite=placement, terrain_suite=terrain_suite)
    trace = []
    for index in range(160):
        observation, info = first.reset(seed=211 if index == 0 else None)
        trace.append((observation, info))
    assert {info["scenario_family"] for _, info in trace} == {
        "canonical",
        "open-siege-placement-v1",
        "terrain-siege-v1",
    }
    assert {
        info["terrain_profile"] for _, info in trace if info["terrain_profile"]
    } == set(CORE_TERRAIN_PROFILES)
    for index, (expected_observation, expected_info) in enumerate(trace):
        observation, info = second.reset(seed=211 if index == 0 else None)
        assert np.array_equal(observation, expected_observation)
        assert info == expected_info
    with pytest.raises(ValueError, match="terrain pool"):
        replace(spec, placement_probability=0.25)


def test_fixed_terrain_invalid_reset_is_transactional(terrain_sources) -> None:
    placement, terrain_suite = terrain_sources
    layout = terrain_suite.layouts[0]
    env = CivSiegeEnv(
        environment=EnvironmentSpec.terrain_fixed("train"),
        suite=placement,
        terrain_suite=terrain_suite,
    )
    env.reset(seed=3, options={"layout_id": layout.layout_id, "engine_seed": 9})
    before = (
        env.game,
        env.game.snapshot(),
        env._source_rng.bit_generator.state,
        env._layout_rng.bit_generator.state,
        env._engine_rng.bit_generator.state,
    )
    for options in (
        {},
        {"layout_id": "missing"},
        {"layout_id": layout.layout_id, "engine_seed": -1},
    ):
        with pytest.raises(ValueError):
            env.reset(options=options)
        assert env.game is before[0]
        assert env.game.snapshot() == before[1]
        assert env._source_rng.bit_generator.state == before[2]
        assert env._layout_rng.bit_generator.state == before[3]
        assert env._engine_rng.bit_generator.state == before[4]


def test_environment_codec_preserves_historical_v2_contract() -> None:
    payload = {
        "version": 1,
        "mode": "canonical",
        "family": None,
        "suite_digest": None,
        "split": None,
        "canonical_probability": 0.0,
    }
    spec = EnvironmentSpec.from_dict(payload)
    assert spec.to_dict() == payload
    env = CivSiegeEnv(environment=spec)
    observation, info = env.reset(seed=5)
    assert observation.shape == (36,)
    assert info["contract_versions"]["observation"] == 2


def test_mm06_suite_is_allowed_for_fixed_evaluation_only() -> None:
    spec = EnvironmentSpec.terrain_fixed(
        "validation", suite_digest=MM06_COMPARISON_TERRAIN_SUITE_DIGEST
    )
    assert spec.suite_digest == MM06_COMPARISON_TERRAIN_SUITE_DIGEST
    with pytest.raises(ValueError, match="terrain pool"):
        replace(
            EnvironmentSpec.terrain_train_pool(),
            suite_digest=MM06_COMPARISON_TERRAIN_SUITE_DIGEST,
        )
