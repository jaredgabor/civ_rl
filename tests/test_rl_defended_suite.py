"""D07 seeded defended layouts, regression mixture, and locked banks."""

from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

from engine.actions import EndTurn
from engine.types import Owner, UnitKind
from rl.defended_env import DefendedMixtureEnv
from rl.defended_evaluate import build_bank, stratify, validate_bank
from rl.defended_suite import (
    MIXTURE,
    DefendedSuite,
    generate_suite,
    regression_manifest,
    save_suite,
    validate_suite,
    verify_regression_manifest,
    verify_witnesses,
)
from rl.ea08_scenario_suite import EA08Scenario, _scenario_id
from rl.environment_spec import EA08Suite


@pytest.fixture(scope="module")
def defended_data():
    return generate_suite(seed=20261021)


@pytest.fixture(scope="module")
def defended(defended_data):
    payload, _, _ = defended_data
    return DefendedSuite(
        Path("synthetic-defended.json"), payload["digest"], validate_suite(payload)
    )


@pytest.fixture(scope="module")
def ea08():
    requests = (
        ("train", "training", 5, 5),
        ("validation", "layout_generalization", 6, 6),
        ("test", "board_extrapolation", 9, 9),
    )
    cases = []
    for split, category, width, height in requests:
        identity = {
            "split": split,
            "category": category,
            "width": width,
            "height": height,
            "city": [2, 2],
            "units": [
                {"kind": int(UnitKind.WARRIOR), "position": [2, 0]},
                {"kind": int(UnitKind.SLINGER), "position": [0, 0]},
            ],
            "turn_limit": 20,
        }
        cases.append(
            EA08Scenario(
                scenario_id=_scenario_id(identity),
                split=split,
                category=category,
                width=width,
                height=height,
                city=(2, 2),
                units=((UnitKind.WARRIOR, (2, 0)), (UnitKind.SLINGER, (0, 0))),
            )
        )
    return EA08Suite(Path("synthetic-ea08.json"), "synthetic-ea08", tuple(cases))


def test_defended_suite_is_split_safe_balanced_and_capture_verified(defended_data):
    payload, witnesses, audit = defended_data
    cases = validate_suite(payload)
    assert payload["sizes"] == {"train": 36, "validation": 12, "test": 12}
    assert audit["by_policy"] == {"aggressive": 20, "defensive": 20, "passive": 20}
    assert audit["garrison_cases_by_policy"]["defensive"] == 20
    assert audit["max_witness_actions"] <= 400
    assert all(case.attacker_count in range(3, 7) for case in cases)
    shapes = {
        split: {
            (case.width, case.height, case.attacker_count)
            for case in cases
            if case.split == split
        }
        for split in ("train", "validation", "test")
    }
    assert all(
        shapes[a].isdisjoint(shapes[b])
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))
    )
    verify_witnesses(payload, cases, witnesses)


def test_tampering_fails_closed(defended_data):
    payload, witnesses, _ = defended_data
    altered = deepcopy(payload)
    altered["cases"][0]["policy"] = "passive"
    with pytest.raises(ValueError):
        validate_suite(altered)
    altered_witness = deepcopy(witnesses)
    altered_witness["witnesses"][0]["capture_turn"] += 1
    with pytest.raises(ValueError, match="does not reproduce"):
        verify_witnesses(payload, validate_suite(payload), altered_witness)


def test_train_sampler_and_fixed_split_guard(defended, ea08):
    env = DefendedMixtureEnv(defended, ea08)
    counts = Counter()
    try:
        for index in range(400):
            observation, info = env.reset(seed=19 if index == 0 else None)
            assert env.observation_space.contains(observation)
            counts[info["scenario_family"]] += 1
            if info["scenario_family"] == "d07-defended":
                assert info["defender_policy"] in ("aggressive", "defensive", "passive")
                assert info["d07_defender_kind"] == "warrior"
        assert 0.67 < counts["d07-defended"] / 400 < 0.83
        assert 0.12 < counts["d07-ea08"] / 400 < 0.28
        assert 0.01 < counts["d07-canonical"] / 400 < 0.10
        with pytest.raises(ValueError, match="cannot select"):
            env.reset(
                options={
                    "family": "defended",
                    "case_id": defended.for_split("train")[0].case_id,
                }
            )
    finally:
        env.close()
    fixed = DefendedMixtureEnv(defended, ea08, split="validation")
    try:
        case = defended.for_split("validation")[0]
        _, info = fixed.reset(options={"family": "defended", "case_id": case.case_id})
        assert info["layout_id"] == case.case_id
        assert info["defender_policy"] == case.policy.value
        index = fixed.candidate_snapshot.actions.index(EndTurn(Owner.ATTACKER))
        _, _, _, _, info = fixed.step(index)
        assert info["defender_action_count"] >= 1
        with pytest.raises(ValueError, match="absent"):
            fixed.reset(
                options={
                    "family": "defended",
                    "case_id": defended.for_split("train")[0].case_id,
                }
            )
    finally:
        fixed.close()


def test_locked_banks_and_regression_manifest(defended, ea08, defended_data, tmp_path):
    manifest = regression_manifest(ea08, defended.digest)
    assert manifest["mixture"] == MIXTURE
    assert manifest["ea08_ids"]["train"] == [ea08.for_split("train")[0].scenario_id]
    payload, witnesses, audit = defended_data
    directory = save_suite(tmp_path / "d07", payload, witnesses, audit, manifest)
    loaded = DefendedSuite.load(directory / "suite.json")
    assert loaded.digest == defended.digest
    assert (
        verify_regression_manifest(directory / "regression.json", loaded, ea08)
        == manifest
    )
    with pytest.raises(FileExistsError):
        save_suite(directory, payload, witnesses, audit, manifest)
    for split in ("validation", "test"):
        bank = build_bank(defended, ea08, split)
        cases = validate_bank(bank, defended, ea08)
        assert len(cases) == 28  # 12 defended + 1 EA08 + canonical, each twice.
        assert Counter(case.family for case in cases) == {
            "defended": 24,
            "ea08": 2,
            "canonical": 2,
        }
        assert {
            case.defender_policy for case in cases if case.family == "defended"
        } == {"aggressive", "defensive", "passive"}
        changed = deepcopy(bank)
        changed["cases"][0]["engine_seed"] += 1
        with pytest.raises(ValueError, match="differs"):
            validate_bank(changed, defended, ea08)
    with pytest.raises(ValueError, match="training split"):
        build_bank(defended, ea08, "train")
    rows = [
        {
            "family": "defended",
            "width": 6,
            "height": 6,
            "attacker_count": 3,
            "defender_policy": "defensive",
            "defender_kind": "warrior",
            "deterministic": True,
            "outcome": "city_captured",
            "turn": 3,
            "action_count": 12,
            "invalid_actions": 0,
            "garrison_at_end": False,
        },
    ]
    summary = stratify(rows)
    assert summary["defender_policy"]["defensive"]["deterministic"]["episodes"] == 1


def test_fixed_nondefended_regression_cases_have_no_defender(defended, ea08):
    env = DefendedMixtureEnv(defended, ea08, split="validation")
    try:
        case = ea08.for_split("validation")[0]
        for family, case_id in (("ea08", case.scenario_id), ("canonical", "canonical")):
            observation, info = env.reset(
                seed=7, options={"family": family, "case_id": case_id}
            )
            assert env.observation_space.contains(observation)
            assert info["scenario_family"] == f"d07-{family}"
            assert info["defender_policy"] is None
            assert info["alive_defenders"] == 0
    finally:
        env.close()
