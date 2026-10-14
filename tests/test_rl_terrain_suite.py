"""TR01 terrain family, generator, witness, and corruption checks."""

from copy import deepcopy
from dataclasses import fields, replace

import pytest

from engine.actions import EndTurn, Move
from engine.scenarios import NO_FEATURES_6X6, ScenarioSpec
from engine.types import Feature, Outcome, Terrain
from replay.record import record_game
from rl.placement_suite import enumerate_candidates
from rl.placements import SPLITS, STRATA, canonical_json, make_placement
from rl.terrain_controller import FeasibilityError, verify_terrain_win, witness_metrics
from rl.terrain_layouts import PROFILES, TerrainLayout, validate_family
from rl.terrain_suite import (
    audit_layouts,
    generate_suite,
    load_and_verify_witnesses,
    load_suite,
    save_proposal,
    suite_digest,
    validate_suite,
    verify_witnesses,
)


@pytest.fixture(scope="module")
def base_suite():
    candidates, _ = enumerate_candidates()
    placements = []
    for split_index, split in enumerate(SPLITS):
        for stratum in STRATA:
            rows = [row for row in candidates if row.stratum == stratum]
            for candidate in rows[split_index * 12 : split_index * 12 + 12]:
                placements.append(
                    make_placement(
                        candidate.city,
                        candidate.warriors,
                        candidate.slinger,
                        split=split,
                    )
                )
    digest = "b" * 64
    return {"digest": digest}, tuple(placements)


@pytest.fixture(scope="module")
def small_terrain_suite(base_suite):
    payload, placements = base_suite
    return (
        *generate_suite(
            payload,
            placements,
            seed=71,
            sizes={"train": 12, "validation": 12, "final": 12},
        ),
        payload,
        placements,
    )


def test_generated_profiles_are_strict_route_affecting_and_engine_valid(
    small_terrain_suite,
) -> None:
    suite, _, _, placement_payload, placements = small_terrain_suite
    layouts = validate_suite(suite, placement_payload, placements)
    assert {layout.profile for layout in layouts} == set(PROFILES)
    for profile in PROFILES:
        layout = next(row for row in layouts if row.profile == profile)
        assert isinstance(layout, TerrainLayout)
        assert layout.scenario().features == NO_FEATURES_6X6
        expected = {
            "hills": {"hills"},
            "mountains": {"mountains"},
            "rivers": {"rivers"},
            "mixed": {"hills", "mountains", "rivers"},
        }[profile]
        assert expected <= set(layout.affected_mechanisms)
        validate_family(layout.scenario())


def test_family_rejects_unapproved_map_roster_and_start_variations(
    small_terrain_suite,
) -> None:
    suite, _, _, placement_payload, placements = small_terrain_suite
    layout = validate_suite(suite, placement_payload, placements)[0]
    scenario = layout.scenario()
    base = ScenarioSpec(
        **{field.name: getattr(scenario, field.name) for field in fields(ScenarioSpec)}
    )
    features = [list(row) for row in NO_FEATURES_6X6]
    features[0][0] = int(Feature.WOODS)
    ocean = [list(row) for row in scenario.terrain]
    occupied = {
        scenario.cities[0].position,
        *(unit.position for unit in scenario.units),
    }
    ocean_tile = next(
        point for point in ((5, 5), (5, 4), (4, 5)) if point not in occupied
    )
    ocean[ocean_tile[0]][ocean_tile[1]] = int(Terrain.OCEAN)
    start_hill = [list(row) for row in scenario.terrain]
    row, col = scenario.units[0].position
    start_hill[row][col] = int(Terrain.HILLS)
    for invalid in (
        replace(base, features=tuple(map(tuple, features))),
        replace(base, terrain=tuple(map(tuple, ocean))),
        replace(base, terrain=tuple(map(tuple, start_hill))),
        replace(base, turn_limit=19),
    ):
        with pytest.raises(ValueError):
            validate_family(invalid)


def test_terrain_controller_is_repeatable_and_obeys_real_movement(
    small_terrain_suite,
) -> None:
    suite, _, _, placement_payload, placements = small_terrain_suite
    layouts = validate_suite(suite, placement_payload, placements)
    mixed = next(row for row in layouts if row.profile == "mixed")
    first = verify_terrain_win(mixed.scenario())
    second = verify_terrain_win(mixed.scenario())
    assert first.actions == second.actions
    assert first.snapshot() == second.snapshot()
    assert first.snapshot().outcome == Outcome.CITY_CAPTURED
    assert first.snapshot().turn <= 20 and len(first.actions) <= 140
    assert any(isinstance(action, Move) for action in first.actions)
    assert any(isinstance(action, EndTurn) for action in first.actions)
    assert record_game(first).verify().snapshot() == first.snapshot()
    metrics = witness_metrics(first)
    assert set(metrics) == {"hill_entries", "river_crossings"}
    with pytest.raises(FeasibilityError, match="route"):
        verify_terrain_win(mixed.scenario(), max_expansions=1)
    with pytest.raises(FeasibilityError, match="limit"):
        verify_terrain_win(mixed.scenario(), max_actions=2)


def test_suite_is_reproducible_balanced_unique_and_audited(
    small_terrain_suite, base_suite
) -> None:
    suite, witnesses, audit, placement_payload, placements = small_terrain_suite
    other = generate_suite(
        *base_suite,
        seed=71,
        sizes={"train": 12, "validation": 12, "final": 12},
    )[0]
    assert other == suite
    layouts = validate_suite(suite, placement_payload, placements)
    assert len(layouts) == len(witnesses["witnesses"]) == 36
    assert len({layout.layout_id for layout in layouts}) == 36
    assert audit["controller_verified"] == 36
    assert audit["candidate_attempts"] >= 36
    assert audit["suite_digest"] == suite["digest"] == witnesses["suite_digest"]
    coverage = audit_layouts(layouts)
    for split in SPLITS:
        assert coverage[split]["count"] == 12
        assert coverage[split]["profile"] == {profile: 3 for profile in PROFILES}
        assert coverage[split]["distance_stratum"] == {stratum: 4 for stratum in STRATA}
        for profile in PROFILES:
            assert coverage[split]["profile_distance"][profile] == {
                stratum: 1 for stratum in STRATA
            }


def test_suite_rejects_corruption_unknown_bases_and_scenario_leakage(
    small_terrain_suite,
) -> None:
    suite, _, _, placement_payload, placements = small_terrain_suite
    changed = deepcopy(suite)
    changed["layouts"][0]["hill_count"] += 1
    changed["digest"] = suite_digest(
        {key: value for key, value in changed.items() if key != "digest"}
    )
    with pytest.raises(ValueError, match="derived fields"):
        validate_suite(changed, placement_payload, placements)

    unknown = deepcopy(suite)
    unknown["layouts"][0]["base_layout_id"] = "p1-unknown"
    unknown["digest"] = suite_digest(
        {key: value for key, value in unknown.items() if key != "digest"}
    )
    with pytest.raises(ValueError, match="unknown base"):
        validate_suite(unknown, placement_payload, placements)

    duplicate = deepcopy(suite)
    duplicate["layouts"][1] = deepcopy(duplicate["layouts"][0])
    duplicate["digest"] = suite_digest(
        {key: value for key, value in duplicate.items() if key != "digest"}
    )
    with pytest.raises(ValueError, match="repeats"):
        validate_suite(duplicate, placement_payload, placements)

    wrong_digest = deepcopy(suite)
    wrong_digest["placement_suite_digest"] = "0" * 64
    wrong_digest["digest"] = suite_digest(
        {key: value for key, value in wrong_digest.items() if key != "digest"}
    )
    with pytest.raises(ValueError, match="placement-suite digest"):
        validate_suite(wrong_digest, placement_payload, placements)


def test_saved_suite_and_witnesses_round_trip_and_reject_tampering(
    small_terrain_suite, tmp_path
) -> None:
    suite, witnesses, audit, placement_payload, placements = small_terrain_suite
    directory = save_proposal(tmp_path / "terrain", suite, witnesses, audit)
    assert (directory / "audit.md").is_file()
    with pytest.raises(FileExistsError):
        save_proposal(directory, suite, witnesses, audit)
    assert load_and_verify_witnesses(
        directory / "witnesses.json",
        suite,
        validate_suite(suite, placement_payload, placements),
    ) == {
        "verified": 36,
        "suite_digest": suite["digest"],
        "controller_version": 1,
    }
    corrupt = deepcopy(witnesses)
    corrupt["witnesses"][0]["replay_digest"] = "0" * 64
    with pytest.raises(ValueError, match="disagrees"):
        verify_witnesses(
            suite,
            validate_suite(suite, placement_payload, placements),
            corrupt,
        )


def test_load_suite_uses_verified_external_parent(
    small_terrain_suite, tmp_path, monkeypatch
) -> None:
    compatible, _, _, placement_payload, placements = small_terrain_suite
    path = tmp_path / "terrain.json"
    path.write_text(canonical_json(compatible))
    monkeypatch.setattr(
        "rl.terrain_suite.load_placement_suite",
        lambda _: (placement_payload, placements),
    )
    loaded, layouts, parent, bases = load_suite(path, tmp_path / "parent.json")
    assert loaded == compatible
    assert len(layouts) == 36
    assert parent["digest"] == placement_payload["digest"]
    assert len(bases) == len(placements)
