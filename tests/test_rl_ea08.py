"""EA08 variable-board and roster execution assessment."""

import json

from rl.baselines import UntrainedPolicy
from rl.ea08_assess import CASE_NAMES, assess_policy, scenario_for_case
from rl.model import ENTITY_ATTENTION_SCORER


def test_ea08_fixtures_cover_board_and_roster_boundaries() -> None:
    scenarios = [scenario_for_case(case) for case in CASE_NAMES]
    assert [(row.width, row.height) for row in scenarios] == [
        (4, 4),
        (6, 6),
        (8, 5),
        (12, 12),
    ]
    assert [len(row.units) for row in scenarios] == [1, 3, 6, 20]
    assert any(unit.owner.name == "DEFENDER" for unit in scenarios[2].units)


def test_bounded_assessment_executes_and_batches_every_size() -> None:
    policy = UntrainedPolicy(seed=808, model_family=ENTITY_ATTENTION_SCORER)
    report = assess_policy(policy, transitions=2, seed=809)
    assert assess_policy(policy, transitions=2, seed=809) == report
    assert report["assessment_version"] == 1
    assert report["heterogeneous_batch_size"] == 4
    assert report["heterogeneous_batch_actions_legal"] is True
    assert [row["case"] for row in report["cases"]] == list(CASE_NAMES)
    assert [row["opening_tokens"] for row in report["cases"]] == [19, 41, 48, 166]
    assert report["cases"][-1]["opening_candidates"] > 115
    assert all(row["invalid_actions"] == 0 for row in report["cases"])
    assert json.loads(json.dumps(report, allow_nan=False)) == report
