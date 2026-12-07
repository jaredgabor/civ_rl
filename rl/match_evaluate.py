"""Fixed-bank evaluation against general-combat scripts on both seats."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from engine.types import Owner
from rl.match_env import MatchCivEnv
from rl.match_scenarios import (
    DEFAULT_BANK,
    DEFAULT_CONFIG,
    SUPPORTED_FAMILIES,
    GeneratorConfig,
    load_validation_bank,
    paired_spec,
)
from rl.match_scripts import ScriptedMatchOpponent, ScriptStyle

EVALUATION_VERSION = 2
EVAL_STYLES = ("aggressive", "cautious", "objective", "cautious-heldout")
EVAL_MODES = ("deterministic", "stochastic")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _seed(*parts: object) -> int:
    return int.from_bytes(
        hashlib.sha256(": ".join(map(str, parts)).encode()).digest()[:4], "big"
    )


def _summary(rows: list[dict], key_fields: tuple[str, ...]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in key_fields)].append(row)
    summary = []
    for key, group in sorted(groups.items()):
        wins = sum(row["result"] == "win" for row in group)
        losses = sum(row["result"] == "loss" for row in group)
        draws = len(group) - wins - losses
        summary.append(
            {
                **dict(zip(key_fields, key, strict=True)),
                "games": len(group),
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "match_score": (wins + 0.5 * draws) / len(group),
                "draw_rate": draws / len(group),
                "mean_rounds": fmean(row["round"] for row in group),
                "mean_learner_actions": fmean(row["learner_actions"] for row in group),
                "mean_engine_actions": fmean(row["engine_actions"] for row in group),
                "mean_reward": fmean(row["reward"] for row in group),
                "action_guard_hits": sum(
                    row["reason"] == "action_limit" for row in group
                ),
            }
        )
    return summary


def evaluate_checkpoint(
    checkpoint: Path,
    bank_path: Path,
    *,
    families: tuple[str, ...],
    cases_per_family: int = 24,
    action_limit: int = 1000,
    config_path: Path = DEFAULT_CONFIG,
    output: Path | None = None,
) -> dict:
    """Evaluate a frozen CPU copy; report every match and grouped scores."""
    if output is not None and output.exists():
        raise FileExistsError(output)
    if not families or any(family not in SUPPORTED_FAMILIES for family in families):
        raise ValueError("evaluation needs known families")
    if type(cases_per_family) is not int or not 1 <= cases_per_family <= 24:
        raise ValueError("evaluation case count must be in [1, 24]")
    config = GeneratorConfig.load(config_path)
    bank, cases = load_validation_bank(bank_path, config)
    model = MaskablePPO.load(checkpoint, device="cpu")
    if model.policy.feature_schema != "match" or model.gamma != 1.0:
        raise ValueError("evaluation checkpoint is not a general-match policy")
    model.policy.eval()
    torch.set_num_threads(1)
    selected = [
        case
        for family in families
        for case in [item for item in cases if item.family == family][:cases_per_family]
    ]
    rows: list[dict] = []
    started = perf_counter()
    for case in selected:
        for owner in Owner:
            for initiative in Owner:
                spec = paired_spec(case, initiative)
                for style_name in EVAL_STYLES:
                    style = (
                        ScriptStyle.CAUTIOUS
                        if style_name == "cautious-heldout"
                        else ScriptStyle(style_name)
                    )
                    heldout = style_name == "cautious-heldout"
                    for mode in EVAL_MODES:
                        engine_seed = _seed(
                            case.case_id, int(owner), int(initiative), style_name
                        )
                        policy_seed = _seed(engine_seed, mode)
                        torch.manual_seed(policy_seed)
                        np.random.seed(policy_seed)
                        env = MatchCivEnv(
                            spec,
                            learner_owner=owner,
                            opponent_factory=lambda engine_seed, s=style, h=heldout: (
                                ScriptedMatchOpponent(engine_seed, s, heldout=h)
                            ),
                            action_limit=action_limit,
                        )
                        observation, _ = env.reset(seed=engine_seed)
                        reward_total = 0.0
                        learner_actions = 0
                        while env.game.result is None:
                            action, _ = model.predict(
                                observation,
                                deterministic=mode == "deterministic",
                                action_masks=env.action_masks(),
                            )
                            observation, reward, terminated, truncated, info = env.step(
                                int(action)
                            )
                            learner_actions += 1
                            reward_total += reward
                            if terminated or truncated:
                                break
                        result = env.game.result
                        rows.append(
                            {
                                "case_id": case.case_id,
                                "family": case.family,
                                "terrain_profile": case.terrain_profile,
                                "fingerprint": case.fingerprint,
                                "learner_owner": owner.name.lower(),
                                "initiative": initiative.name.lower(),
                                "script_style": style_name,
                                "mode": mode,
                                "engine_seed": engine_seed,
                                "policy_seed": policy_seed,
                                "result": "draw"
                                if result.winner is None
                                else "win"
                                if result.winner == owner
                                else "loss",
                                "reason": result.reason.value,
                                "round": result.round,
                                "learner_actions": learner_actions,
                                "engine_actions": len(env.game.actions),
                                "reward": reward_total,
                            }
                        )
                        env.close()
    report = {
        "version": EVALUATION_VERSION,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha(checkpoint),
        "bank": str(bank_path.resolve()),
        "bank_digest": bank["digest"],
        "config": str(config_path.resolve()),
        "families": families,
        "cases_per_family": cases_per_family,
        "action_limit": action_limit,
        "elapsed_seconds": perf_counter() - started,
        "episodes": len(rows),
        "overall": _summary(rows, ("family", "mode")),
        "by_style": _summary(rows, ("family", "mode", "script_style")),
        "by_seat": _summary(rows, ("family", "mode", "learner_owner")),
        "by_initiative": _summary(rows, ("family", "mode", "initiative")),
        "by_terrain_profile": _summary(rows, ("family", "mode", "terrain_profile")),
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
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--family", choices=SUPPORTED_FAMILIES, action="append", required=True
    )
    parser.add_argument("--cases-per-family", type=int, default=24)
    parser.add_argument("--action-limit", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_checkpoint(
        args.checkpoint,
        args.bank,
        families=tuple(dict.fromkeys(args.family)),
        cases_per_family=args.cases_per_family,
        action_limit=args.action_limit,
        config_path=args.config,
        output=args.output,
    )
    print(
        json.dumps(
            {
                "episodes": report["episodes"],
                "elapsed_seconds": report["elapsed_seconds"],
                "overall": report["overall"],
                "report": str(args.output / "report.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
