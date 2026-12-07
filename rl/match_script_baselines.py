"""Fixed-bank script-versus-script baselines for asymmetric match objectives."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

from engine.game import Game
from engine.types import Owner
from rl.match_scenarios import (
    DEFAULT_BANK,
    DEFAULT_CONFIG,
    FAMILIES,
    GeneratorConfig,
    load_validation_bank,
    paired_spec,
)
from rl.match_scripts import TRAINING_STYLES, ScriptedMatchOpponent, ScriptStyle

BASELINE_VERSION = 1


def _seed(*parts: object) -> int:
    return int.from_bytes(
        hashlib.sha256(": ".join(map(str, parts)).encode()).digest()[:4], "big"
    )


def _summarize(rows: list[dict], fields: tuple[str, ...]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    summary = []
    for key, group in sorted(groups.items()):
        attacker_wins = sum(row["winner"] == "attacker" for row in group)
        defender_wins = sum(row["winner"] == "defender" for row in group)
        draws = len(group) - attacker_wins - defender_wins
        summary.append(
            {
                **dict(zip(fields, key, strict=True)),
                "games": len(group),
                "attacker_wins": attacker_wins,
                "defender_wins": defender_wins,
                "draws": draws,
                "attacker_match_score": (attacker_wins + 0.5 * draws) / len(group),
                "defender_match_score": (defender_wins + 0.5 * draws) / len(group),
                "mean_rounds": fmean(row["round"] for row in group),
                "mean_engine_actions": fmean(row["engine_actions"] for row in group),
            }
        )
    return summary


def evaluate_script_baselines(
    bank_path: Path = DEFAULT_BANK,
    *,
    config_path: Path = DEFAULT_CONFIG,
    families: tuple[str, ...] = FAMILIES,
    cases_per_family: int = 24,
    styles: tuple[ScriptStyle, ...] = TRAINING_STYLES,
    output: Path | None = None,
) -> dict:
    if output is not None and output.exists():
        raise FileExistsError(output)
    if not families or any(family not in FAMILIES for family in families):
        raise ValueError("script baseline needs known families")
    if not styles or any(style not in TRAINING_STYLES for style in styles):
        raise ValueError("script baseline needs training script styles")
    config = GeneratorConfig.load(config_path)
    bank, cases = load_validation_bank(bank_path, config)
    if not 1 <= cases_per_family <= config.layouts_per_family:
        raise ValueError("script baseline case count is outside the bank")
    selected = [
        case
        for family in families
        for case in [item for item in cases if item.family == family][:cases_per_family]
    ]
    rows: list[dict] = []
    started = perf_counter()
    for case in selected:
        for initiative in Owner:
            for attacker_style in styles:
                for defender_style in styles:
                    engine_seed = _seed(case.case_id, int(initiative))
                    game = Game(paired_spec(case, initiative), seed=engine_seed)
                    scripts = {
                        Owner.ATTACKER: ScriptedMatchOpponent(
                            _seed(engine_seed, attacker_style.value), attacker_style
                        ),
                        Owner.DEFENDER: ScriptedMatchOpponent(
                            _seed(engine_seed, defender_style.value), defender_style
                        ),
                    }
                    while game.result is None:
                        if len(game.actions) >= 1000:
                            raise RuntimeError("script baseline exceeded action guard")
                        action = scripts[game.state.active_owner].choose_action(game)
                        if action not in game.legal_actions():
                            raise RuntimeError(
                                "script baseline chose an illegal action"
                            )
                        game.apply(action)
                    rows.append(
                        {
                            "case_id": case.case_id,
                            "family": case.family,
                            "terrain_profile": case.terrain_profile,
                            "fingerprint": case.fingerprint,
                            "initiative": initiative.name.lower(),
                            "attacker_style": attacker_style.value,
                            "defender_style": defender_style.value,
                            "engine_seed": engine_seed,
                            "winner": (
                                "draw"
                                if game.result.winner is None
                                else game.result.winner.name.lower()
                            ),
                            "reason": game.result.reason.value,
                            "round": game.result.round,
                            "engine_actions": len(game.actions),
                        }
                    )
    report = {
        "version": BASELINE_VERSION,
        "bank": str(bank_path.resolve()),
        "bank_digest": bank["digest"],
        "config": str(config_path.resolve()),
        "families": families,
        "cases_per_family": cases_per_family,
        "styles": [style.value for style in styles],
        "episodes": len(rows),
        "elapsed_seconds": perf_counter() - started,
        "overall": _summarize(rows, ("family",)),
        "by_initiative": _summarize(rows, ("family", "initiative")),
        "by_style": _summarize(rows, ("family", "attacker_style", "defender_style")),
        "rows": rows,
    }
    if output is not None:
        output.mkdir(parents=True)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        with (output / "episodes.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--family", choices=FAMILIES, action="append")
    parser.add_argument("--cases-per-family", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_script_baselines(
        args.bank,
        config_path=args.config,
        families=tuple(dict.fromkeys(args.family or FAMILIES)),
        cases_per_family=args.cases_per_family,
        output=args.output,
    )
    print(
        json.dumps(
            {"episodes": report["episodes"], "overall": report["overall"]}, indent=2
        )
    )


if __name__ == "__main__":
    main()
