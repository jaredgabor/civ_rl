"""D12 mixture and checkpoint-selection contracts (not run during setup)."""

import pytest

from rl.d12_env import D12_MIXTURE
from rl.d12_train import ROLLOUT_SIZE, _selection, train
from rl.defended_suite import MIXTURE


def _full_report(*, defender_rate=0.75, ea08_rate=0.9):
    def both(rate):
        return {
            mode: {"capture_rate": rate} for mode in ("deterministic", "stochastic")
        }

    return {
        "summary": {
            "defender_policy": {
                name: both(defender_rate)
                for name in ("aggressive", "defensive", "passive")
            },
            "family": {
                "defended": both(defender_rate),
                "ea08": both(ea08_rate),
                "canonical": both(1.0),
            },
        }
    }


def _tactical_report(deterministic, stochastic):
    return {
        "summary": {
            "tactic": {
                "deterministic": {"captures": deterministic},
                "stochastic": {"captures": stochastic},
            }
        }
    }


def test_d12_mixture_preserves_d08_conditional_proportions():
    assert D12_MIXTURE == {"d08": 0.8, "tactical": 0.2}
    assert MIXTURE == {"defended": 0.75, "ea08": 0.2, "canonical": 0.05}
    assert D12_MIXTURE["d08"] * MIXTURE["defended"] == pytest.approx(0.6)


def test_d12_selection_requires_both_full_episode_gate_and_tactical_gain():
    baseline = {"deterministic": 2, "stochastic": 2}
    eligible, score = _selection(_full_report(), _tactical_report(3, 2), baseline)
    assert eligible and score[:3] == [5, 3, 2]
    assert not _selection(_full_report(), _tactical_report(2, 2), baseline)[0]
    assert not _selection(
        _full_report(defender_rate=0.5), _tactical_report(3, 2), baseline
    )[0]
    assert not _selection(
        _full_report(ea08_rate=0.8), _tactical_report(3, 2), baseline
    )[0]


def test_d12_rejects_non_rollout_budget_before_writing(tmp_path):
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="multiple"):
        train(
            seed=0,
            checkpoint="missing.zip",
            output=output,
            defended_suite_path="missing.json",
            ea08_suite_path="missing.json",
            tactical_suite_path="missing.json",
            steps=ROLLOUT_SIZE - 1,
        )
    assert not output.exists()
