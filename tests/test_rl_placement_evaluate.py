"""Step 1 case banks, ranking, RNG isolation, and replay linkage."""

import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from replay.record import load_record
from rl.baselines import RandomLegalPolicy
from rl.environment_spec import ACCEPTED_SUITE_DIGEST, PlacementSuite
from rl.placement_evaluate import (
    EvaluationCase,
    ReferenceControllerPolicy,
    build_cases,
    cases_digest,
    compare_saved_reports,
    evaluate_cases,
    placement_selection_score,
    save_placement_report,
)
from rl.placements import make_placement


@pytest.fixture
def suite():
    rows = (
        make_placement((2, 5), ((0, 3), (0, 4)), (0, 5), split="validation"),
        make_placement((2, 5), ((0, 3), (0, 4)), (0, 5), split="final"),
    )
    return PlacementSuite(Path("fixture"), ACCEPTED_SUITE_DIGEST, rows)


def test_case_banks_are_explicit_and_disjoint(suite):
    validation = build_cases(suite, "placement_validation")
    final = build_cases(suite, "placement_final")
    canonical = build_cases(suite, "canonical_validation")
    assert len(validation) == 3 and len(final) == 6 and len(canonical) == 51
    assert sum(case.deterministic for case in validation) == 1
    assert not {case.sampling_seed for case in validation} & {
        case.sampling_seed for case in final
    }
    assert cases_digest(validation) == cases_digest(
        build_cases(suite, "placement_validation")
    )
    assert all(case.layout_id == "canonical" for case in canonical)


def test_reference_wins_placement_and_replay_is_standalone(suite, tmp_path):
    case = build_cases(suite, "placement_validation")[:1]
    report = evaluate_cases(ReferenceControllerPolicy(), suite, case)
    assert report.summary["deterministic"]["captures"] == 1
    assert report.episodes[0]["layout_id"] == case[0].layout_id
    assert report.episodes[0]["suite_digest"] == ACCEPTED_SUITE_DIGEST
    assert report.episodes[0]["discounted_shaping_return"] == pytest.approx(0, abs=1e-9)
    destination = save_placement_report(report, tmp_path / "report")
    key = next(iter(report.replays))
    saved = load_record(destination / f"{key}.json")
    assert saved.verify().state.outcome.value == "city_captured"
    sidecar = json.loads((destination / f"{key}.rl.json").read_text())
    assert sidecar["replay_digest"] == saved.digest
    assert sidecar["case"]["case_id"] == case[0].case_id
    assert report.to_dict()["evaluation_version"] == 4
    assert (
        report.summary["by_tag_mode"]["distance_stratum"]["2"]["deterministic"][
            "captures"
        ]
        == 1
    )
    comparison = compare_saved_reports((destination / "report.json",))
    assert comparison["case_digest"] == report.case_digest
    with pytest.raises(ValueError, match="historical"):
        historical = destination / "historical.json"
        historical.write_text('{"evaluation_version": 2}')
        compare_saved_reports((historical,))


def test_random_case_repeatable_and_global_rngs_unchanged(suite):
    case = build_cases(suite, "placement_validation")[1:2]
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state().clone()
    first = evaluate_cases(RandomLegalPolicy(), suite, case)
    second = evaluate_cases(RandomLegalPolicy(), suite, case)
    assert first.episodes == second.episodes
    assert first.sidecars == second.sidecars
    assert random.getstate() == python_state
    assert np.array_equal(np.random.get_state()[1], numpy_state[1])
    assert torch.equal(torch.random.get_rng_state(), torch_state)
    with pytest.raises(ValueError, match="deterministic"):
        evaluate_cases(
            RandomLegalPolicy(), suite, build_cases(suite, "placement_validation")[:1]
        )


def test_canonical_gate_dominates_placement_speed(suite):
    policy = ReferenceControllerPolicy()
    placement = evaluate_cases(
        policy, suite, build_cases(suite, "placement_validation")[:1]
    )
    canonical = evaluate_cases(
        policy, suite, build_cases(suite, "canonical_validation")[:2]
    )
    winning = placement_selection_score(placement, canonical)
    bad = replace(
        canonical,
        episodes=(
            canonical.episodes[0],
            {**canonical.episodes[1], "outcome": "turn_limit"},
        ),
    )
    assert winning[0] == 1
    assert placement_selection_score(placement, bad)[0] == 0
    faster = replace(placement, episodes=({**placement.episodes[0], "turn": 1},))
    assert (
        placement_selection_score(faster, canonical) == winning
    )  # speed considers sampled wins
    with pytest.raises(ValueError, match="validation banks"):
        placement_selection_score(replace(placement, bank="placement_final"), canonical)


def test_invalid_or_mixed_cases_rejected(suite):
    cases = build_cases(suite, "placement_validation")
    with pytest.raises(ValueError):
        evaluate_cases(ReferenceControllerPolicy(), suite, (cases[0], cases[0]))
    with pytest.raises(ValueError):
        evaluate_cases(
            ReferenceControllerPolicy(),
            suite,
            (cases[0], build_cases(suite, "placement_final")[0]),
        )
    with pytest.raises(ValueError):
        EvaluationCase("x", "placement_validation", "x", "final", 0, 0, True)
