"""Paired fixed-bank policy matches and opponent payoff matrices."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch

from engine.types import Owner
from rl.match_env import MatchCivEnv
from rl.match_pool import FrozenPolicyOpponent, OpponentPool
from rl.match_scenarios import (
    DEFAULT_BANK,
    DEFAULT_CONFIG,
    SUPPORTED_FAMILIES,
    GeneratorConfig,
    load_validation_bank,
    paired_spec,
)

PAYOFF_VERSION = 1


def _seed(*parts: object) -> int:
    return int.from_bytes(
        hashlib.sha256(": ".join(map(str, parts)).encode()).digest()[:4], "big"
    )


def _summaries(rows: list[dict], fields: tuple[str, ...]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[field] for field in fields)].append(row)
    result = []
    for key, group in sorted(grouped.items()):
        wins = sum(row["result"] == "win" for row in group)
        draws = sum(row["result"] == "draw" for row in group)
        result.append(
            {
                **dict(zip(fields, key, strict=True)),
                "games": len(group),
                "wins": wins,
                "draws": draws,
                "losses": len(group) - wins - draws,
                "match_score": (wins + 0.5 * draws) / len(group),
                "action_guard_hits": sum(
                    row["reason"] == "action_limit" for row in group
                ),
            }
        )
    return result


def evaluate_payoffs(
    pool_manifest: Path,
    *,
    bank_path: Path = DEFAULT_BANK,
    config_path: Path = DEFAULT_CONFIG,
    families: tuple[str, ...] = ("elimination_3v3",),
    cases_per_family: int = 1,
    action_limit: int = 1000,
    output: Path | None = None,
) -> dict:
    """Score each ordered policy pair on identical layouts in both seats."""
    if (
        not families
        or any(family not in SUPPORTED_FAMILIES for family in families)
        or type(cases_per_family) is not int
        or not 1 <= cases_per_family <= 24
        or type(action_limit) is not int
        or action_limit <= 0
    ):
        raise ValueError("invalid payoff families, case count, or action limit")
    if output is not None and output.exists():
        raise FileExistsError(output)
    pool = OpponentPool(pool_manifest)
    config = GeneratorConfig.load(config_path)
    bank, cases = load_validation_bank(bank_path, config)
    selected = [
        case
        for family in families
        for case in [item for item in cases if item.family == family][:cases_per_family]
    ]
    if len(selected) != len(families) * cases_per_family:
        raise ValueError("payoff bank lacks requested cases")
    torch.set_num_threads(1)
    rows = []
    names = tuple(pool.entries)
    for name_a in names:
        learner = pool.model(name_a)
        for name_b in names:
            rival = pool.model(name_b)
            for case in selected:
                for initiative in Owner:
                    spec = paired_spec(case, initiative)
                    for mode in ("deterministic", "stochastic"):
                        engine_seed = _seed(case.case_id, int(initiative), mode)
                        for owner in Owner:
                            env = MatchCivEnv(
                                spec,
                                learner_owner=owner,
                                opponent_factory=lambda seed, m=rival, d=mode: (
                                    FrozenPolicyOpponent(
                                        m, seed, deterministic=d == "deterministic"
                                    )
                                ),
                                action_limit=action_limit,
                            )
                            with torch.random.fork_rng(devices=[]):
                                torch.manual_seed(_seed(engine_seed, name_a))
                                observation, _ = env.reset(seed=engine_seed)
                                learner_actions = 0
                                while env.game.result is None:
                                    with torch.inference_mode():
                                        index, _ = learner.predict(
                                            observation,
                                            deterministic=mode == "deterministic",
                                            action_masks=env.action_masks(),
                                        )
                                    observation, _, done, _, _ = env.step(int(index))
                                    learner_actions += 1
                                    if done:
                                        break
                            match = env.game.result
                            rows.append(
                                {
                                    "policy_a": name_a,
                                    "policy_b": name_b,
                                    "case_id": case.case_id,
                                    "family": case.family,
                                    "mode": mode,
                                    "learner_owner": owner.name.lower(),
                                    "initiative": initiative.name.lower(),
                                    "engine_seed": engine_seed,
                                    "result": "draw"
                                    if match.winner is None
                                    else "win"
                                    if match.winner == owner
                                    else "loss",
                                    "reason": match.reason.value,
                                    "round": match.round,
                                    "learner_actions": learner_actions,
                                    "engine_actions": len(env.game.actions),
                                }
                            )
                            env.close()
    report = {
        "version": PAYOFF_VERSION,
        "pool_manifest": str(pool.manifest_path),
        "pool_manifest_sha256": hashlib.sha256(
            pool.manifest_path.read_bytes()
        ).hexdigest(),
        "bank": str(bank_path.resolve()),
        "bank_digest": bank["digest"],
        "families": families,
        "cases_per_family": cases_per_family,
        "action_limit": action_limit,
        "episodes": len(rows),
        "matrix": _summaries(rows, ("family", "mode", "policy_a", "policy_b")),
        "by_seat": _summaries(
            rows, ("family", "mode", "policy_a", "policy_b", "learner_owner")
        ),
        "rows": rows,
    }
    if output is not None:
        output.mkdir(parents=True)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        with (output / "episodes.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--family", choices=SUPPORTED_FAMILIES, action="append", default=[]
    )
    parser.add_argument("--cases-per-family", type=int, default=1)
    parser.add_argument("--action-limit", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_payoffs(
        args.pool,
        bank_path=args.bank,
        config_path=args.config,
        families=tuple(dict.fromkeys(args.family or ["elimination_3v3"])),
        cases_per_family=args.cases_per_family,
        action_limit=args.action_limit,
        output=args.output,
    )
    print(
        json.dumps(
            {"episodes": result["episodes"], "matrix": result["matrix"]}, indent=2
        )
    )


if __name__ == "__main__":
    main()
