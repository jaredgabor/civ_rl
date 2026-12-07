"""EA06 bounded profiling mechanics and report schema."""

import json
from argparse import Namespace

from rl.entity_preflight import (
    CASES,
    maximum_entity_scenario,
    profile_case,
    run_preflight,
)
from rl.model import EXPECTED_ENTITY_PARAMETER_COUNT


def test_maximum_profile_fixture_reaches_frozen_capacities() -> None:
    scenario = maximum_entity_scenario()
    assert (scenario.width, scenario.height) == (12, 12)
    assert len(scenario.units) == 20
    assert len(scenario.cities) == 1


def test_tiny_real_smokes_update_finitely_without_invalid_actions() -> None:
    results = [
        profile_case(case, steps=4, batch_size=4, epochs=1, evaluation_steps=2, seed=91)
        for case in CASES
    ]
    assert results[0].opening_candidates > 0
    assert results[1].opening_candidates > 115
    assert results[0].opening_state_tokens == 41
    assert results[1].opening_state_tokens == 166
    assert results[0].observation_bytes == results[1].observation_bytes
    for result in results:
        assert result.rollout_actions == 4
        assert result.optimizer_updates == 1
        assert result.rollout_seconds > 0
        assert result.update_seconds > 0
        assert result.evaluation_seconds > 0
        assert result.rollout_buffer_bytes > result.observation_bytes
        assert result.invalid_actions == 0
        assert result.changed_parameter_tensors > 0
        assert result.finite_parameters
        assert result.finite_training_diagnostics
        assert result.peak_rss_bytes > 0


def test_isolated_preflight_report_is_json_serializable() -> None:
    args = Namespace(
        steps=4,
        batch_size=4,
        epochs=1,
        evaluation_steps=1,
        seed=92,
    )
    report = run_preflight(args)
    assert report["preflight_version"] == 1
    assert report["model"]["parameter_count"] == EXPECTED_ENTITY_PARAMETER_COUNT
    assert [row["case"] for row in report["cases"]] == list(CASES)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
