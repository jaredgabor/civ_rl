"""SP07 fixed-bank script baselines for role difficulty."""

from __future__ import annotations

from rl.match_script_baselines import evaluate_script_baselines
from rl.match_scripts import ScriptStyle


def test_script_baselines_cover_both_initiatives_and_style_pairs(tmp_path) -> None:
    options = dict(
        families=("pursuit_3v1",),
        cases_per_family=1,
        styles=(ScriptStyle.AGGRESSIVE, ScriptStyle.OBJECTIVE),
    )
    report = evaluate_script_baselines(output=tmp_path / "baseline", **options)
    assert report["episodes"] == 8
    assert len(report["by_style"]) == 4
    assert {row["initiative"] for row in report["rows"]} == {
        "attacker",
        "defender",
    }
    assert (
        sum(
            report["overall"][0][key]
            for key in ("attacker_wins", "defender_wins", "draws")
        )
        == 8
    )
    assert (tmp_path / "baseline/episodes.csv").is_file()
    again = evaluate_script_baselines(**options)
    assert report["rows"] == again["rows"]
