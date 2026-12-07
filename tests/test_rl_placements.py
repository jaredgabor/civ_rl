"""P01 placement family, suite, and independent feasibility-witness checks."""

from copy import deepcopy
from dataclasses import fields, replace

import pytest

from engine.actions import Move
from engine.map import hex_distance
from engine.rules import STANDARD_RULES
from engine.scenarios import (
    NO_FEATURES_6X6,
    PLAIN_6X6,
    InitialSiegeScenario,
    ScenarioSpec,
    UnitPlacement,
)
from engine.types import Feature, Outcome, Owner, Terrain, UnitKind
from replay.record import record_game
from rl.placement_controller import FeasibilityError, verify_placement_win
from rl.placement_suite import (
    audit_layouts,
    generate_suite,
    load_and_verify_witnesses,
    load_suite,
    save_proposal,
    suite_digest,
    validate_suite,
    verify_witnesses,
)
from rl.placements import (
    BOUNDARY_EDGES,
    CITY_LOCATIONS,
    STRATA,
    make_placement,
    placement_from_dict,
    placement_key,
    validate_family,
)


@pytest.fixture(scope="module")
def small_suite():
    return generate_suite(seed=23, sizes={"train": 54, "validation": 54, "final": 54})


def test_family_accepts_original_structure_but_rejects_rule_or_map_changes() -> None:
    canonical = InitialSiegeScenario()
    validate_family(canonical)
    base = ScenarioSpec(
        **{field.name: getattr(canonical, field.name) for field in fields(ScenarioSpec)}
    )
    terrain = [list(row) for row in PLAIN_6X6]
    terrain[0][0] = int(Terrain.HILLS)
    features = [list(row) for row in NO_FEATURES_6X6]
    features[0][0] = int(Feature.WOODS)
    variants = (
        replace(base, terrain=tuple(map(tuple, terrain))),
        replace(base, features=tuple(map(tuple, features))),
        replace(base, rivers=(((0, 0), (0, 1)),)),
        replace(base, turn_limit=19),
        replace(base, rules=replace(STANDARD_RULES, city_heal=0)),
        replace(
            base,
            units=(
                canonical.units[0],
                canonical.units[1],
                UnitPlacement(Owner.ATTACKER, UnitKind.ARCHER, (2, 2)),
            ),
        ),
    )
    for variant in variants:
        with pytest.raises(ValueError):
            validate_family(variant)


def test_layout_identity_and_tags_ignore_warrior_swap() -> None:
    one = make_placement((0, 0), ((5, 4), (5, 5)), (4, 5), split="train")
    swapped = make_placement((0, 0), ((5, 5), (5, 4)), (4, 5), split="final")
    assert one.layout_id == swapped.layout_id
    assert one.warriors == swapped.warriors == ((5, 4), (5, 5))
    assert placement_key(one.city, one.warriors, one.slinger) == placement_key(
        swapped.city, swapped.warriors, swapped.slinger
    )
    assert one.distance_stratum == "4+"
    assert one.city_location == "corner"
    assert 0 <= one.direction_sector < 6
    assert placement_from_dict(one.to_dict()) == one
    assert (
        max(
            hex_distance(a, b)
            for a in (*one.warriors, one.slinger)
            for b in (*one.warriors, one.slinger)
        )
        <= 2
    )
    with pytest.raises(ValueError, match="distinct"):
        make_placement((0, 0), ((5, 4), (5, 4)), (4, 5), split="train")
    canonical = make_placement((3, 3), ((3, 1), (4, 2)), (2, 2), split="train")
    assert canonical.minimum_distance == 2


@pytest.mark.parametrize(
    ("city", "warriors", "slinger"),
    [
        ((3, 3), ((3, 0), (4, 0)), (2, 0)),
        ((0, 0), ((5, 4), (5, 5)), (4, 5)),
        ((5, 5), ((0, 0), (0, 1)), (1, 0)),
    ],
)
def test_controller_produces_repeatable_engine_verified_capture(
    city, warriors, slinger
) -> None:
    layout = make_placement(city, warriors, slinger, split="train")
    first = verify_placement_win(layout.scenario())
    second = verify_placement_win(layout.scenario())
    assert first.actions == second.actions
    assert first.snapshot() == second.snapshot()
    assert first.snapshot().outcome == Outcome.CITY_CAPTURED
    assert first.snapshot().turn <= 20
    assert len(first.actions) <= 140
    assert any(isinstance(action, Move) for action in first.actions)
    assert record_game(first).verify().snapshot() == first.snapshot()


def test_controller_limits_are_real_and_fail_closed() -> None:
    layout = make_placement((0, 0), ((5, 4), (5, 5)), (4, 5), split="train")
    with pytest.raises(FeasibilityError, match="search"):
        verify_placement_win(layout.scenario(), max_expansions=1)
    with pytest.raises(FeasibilityError, match="limit"):
        verify_placement_win(layout.scenario(), max_actions=5)


def test_generated_suite_is_balanced_nonoverlapping_and_covered(small_suite) -> None:
    suite, witnesses, audit = small_suite
    layouts = validate_suite(suite)
    assert len(layouts) == len(witnesses["witnesses"]) == 162
    assert audit["controller_attempts"] >= 162
    assert audit["controller_verified"] == 162
    assert suite["digest"] == audit["suite_digest"] == witnesses["suite_digest"]
    assert audit["enumeration"]["excluded_canonical_and_warrior_swap"] == 1
    assert "actions" not in suite["layouts"][0]
    assert len({row.layout_id for row in layouts}) == len(layouts)
    canonical = InitialSiegeScenario()
    canonical_key = placement_key(
        canonical.cities[0].position,
        (canonical.units[0].position, canonical.units[1].position),
        canonical.units[2].position,
    )
    assert canonical_key not in {
        placement_key(row.city, row.warriors, row.slinger) for row in layouts
    }
    coverage = audit_layouts(layouts)
    for split in ("train", "validation", "final"):
        assert coverage[split]["count"] == 54
        assert coverage[split]["distance_stratum"] == {s: 18 for s in STRATA}
        for stratum in STRATA:
            tags = coverage[split]["stratum_coverage"][stratum]
            assert all(tags["direction_sector"].values())
            assert all(tags["city_location"][location] for location in CITY_LOCATIONS)
            assert all(tags["edge_start"][edge] for edge in BOUNDARY_EDGES)


def test_suite_reproducible_and_rejects_relabelled_or_swapped_leakage(
    small_suite,
) -> None:
    suite, _, _ = small_suite
    other, _, _ = generate_suite(
        seed=23, sizes={"train": 54, "validation": 54, "final": 54}
    )
    assert other == suite
    changed = deepcopy(suite)
    changed["layouts"][1]["city_location"] = "corner"
    changed["digest"] = suite_digest(
        {k: v for k, v in changed.items() if k != "digest"}
    )
    with pytest.raises(ValueError, match="tags"):
        validate_suite(changed)
    wrong_type = deepcopy(suite)
    sector_one = next(
        row for row in wrong_type["layouts"] if row["direction_sector"] == 1
    )
    sector_one["direction_sector"] = True
    wrong_type["digest"] = suite_digest(
        {k: v for k, v in wrong_type.items() if k != "digest"}
    )
    with pytest.raises(ValueError, match="tags"):
        validate_suite(wrong_type)
    swapped = deepcopy(suite)
    swapped["layouts"][54] = deepcopy(swapped["layouts"][0])
    swapped["layouts"][54]["split"] = "validation"
    swapped["digest"] = suite_digest(
        {k: v for k, v in swapped.items() if k != "digest"}
    )
    with pytest.raises(ValueError, match="repeats"):
        validate_suite(swapped)
    canonical = deepcopy(suite)
    opening = InitialSiegeScenario()
    canonical["layouts"][0] = make_placement(
        opening.cities[0].position,
        (opening.units[0].position, opening.units[1].position),
        opening.units[2].position,
        split="train",
    ).to_dict()
    canonical["digest"] = suite_digest(
        {k: v for k, v in canonical.items() if k != "digest"}
    )
    with pytest.raises(ValueError, match="canonical benchmark"):
        validate_suite(canonical)


def test_generator_can_exclude_a_frozen_suite(small_suite) -> None:
    suite, _, _ = small_suite
    old_layouts = validate_suite(suite)
    excluded = frozenset(
        placement_key(row.city, row.warriors, row.slinger) for row in old_layouts
    )
    new_suite, _, audit = generate_suite(
        seed=29,
        sizes={"train": 54, "validation": 54, "final": 54},
        excluded_keys=excluded,
    )
    new_layouts = validate_suite(new_suite)
    new_keys = {
        placement_key(row.city, row.warriors, row.slinger) for row in new_layouts
    }
    assert not excluded & new_keys
    assert audit["excluded_candidates"] == len(excluded)
    with pytest.raises(ValueError, match="frozenset"):
        generate_suite(
            seed=29,
            sizes={"train": 54, "validation": 54, "final": 54},
            excluded_keys=set(),
        )


def test_saved_suite_and_separate_witnesses_replay_and_reject_tampering(
    small_suite, tmp_path
) -> None:
    suite, witnesses, audit = small_suite
    directory = save_proposal(tmp_path / "proposal", suite, witnesses, audit)
    with pytest.raises(FileExistsError):
        save_proposal(directory, suite, witnesses, audit)
    loaded, layouts = load_suite(directory / "suite.json")
    assert loaded == suite
    assert load_and_verify_witnesses(directory / "witnesses.json", loaded, layouts) == {
        "verified": 162,
        "suite_digest": suite["digest"],
        "controller_version": 1,
    }
    corrupt = deepcopy(witnesses)
    corrupt["witnesses"][0]["replay_digest"] = "0" * 64
    with pytest.raises(ValueError, match="disagrees"):
        verify_witnesses(suite, layouts, corrupt)
    broken_suite = deepcopy(suite)
    broken_suite["layouts"][0]["city"][0] = 5
    with pytest.raises(ValueError, match="digest"):
        validate_suite(broken_suite)
