"""Split-safe evaluation and reporting for the EA08 variable-size suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np

from engine.types import Outcome
from replay.codec import canonical_json
from rl.baselines import (
    ModelPolicy,
    cpu_threads,
    policy_uses_mps,
    preserve_random_state,
    seed_sampling,
)
from rl.config import EVALUATION_ACTION_LIMIT, AgentConfig, validate_seed
from rl.environment_spec import EA08Suite, EnvironmentSpec
from rl.model import ENTITY_ATTENTION_SCORER, make_environment
from rl.placement_evaluate import typed_action_kind
from rl.rewards import reward_parameters

REPORT_VERSION = 1
CASE_BANK_VERSION = 1
VALIDATION_CATEGORIES = ("layout_generalization", "size_interpolation")
TEST_CATEGORIES = (
    "board_extrapolation",
    "roster_extrapolation",
    "joint_extrapolation",
)


@dataclass(frozen=True, slots=True)
class EA08EvaluationCase:
    case_id: str
    split: str
    scenario_id: str
    category: str
    engine_seed: int
    sampling_seed: int
    deterministic: bool


def build_cases(
    suite: EA08Suite, split: str, *, stochastic_samples: int = 1
) -> tuple[EA08EvaluationCase, ...]:
    """Build fixed validation/test banks; the training split is never evaluable."""
    if split not in ("validation", "test"):
        raise ValueError("EA08 evaluation supports validation or test only")
    if type(stochastic_samples) is not int or stochastic_samples < 1:
        raise ValueError("stochastic_samples must be a positive integer")
    seed_base = 8_080_000 if split == "validation" else 8_090_000
    cases = []
    for index, scenario in enumerate(suite.for_split(split)):
        for sample in range(-1, stochastic_samples):
            deterministic = sample == -1
            label = "det" if deterministic else f"sample-{sample:02d}"
            cases.append(
                EA08EvaluationCase(
                    case_id=f"ea08-{split}-{index:03d}-{label}",
                    split=split,
                    scenario_id=scenario.scenario_id,
                    category=scenario.category,
                    engine_seed=seed_base + index,
                    sampling_seed=seed_base
                    + 10_000
                    + index * (stochastic_samples + 1)
                    + sample
                    + 1,
                    deterministic=deterministic,
                )
            )
    return tuple(cases)


def cases_digest(cases: tuple[EA08EvaluationCase, ...]) -> str:
    return hashlib.sha256(
        canonical_json([asdict(case) for case in cases]).encode()
    ).hexdigest()


def _mode_summary(rows: list[dict]) -> dict:
    captures = [row for row in rows if row["outcome"] == Outcome.CITY_CAPTURED.value]
    timeouts = [row for row in rows if row["outcome"] == Outcome.TURN_LIMIT.value]
    return {
        "episodes": len(rows),
        "captures": len(captures),
        "capture_rate": len(captures) / len(rows) if rows else 0.0,
        "mean_capture_turn": fmean(row["turn"] for row in captures)
        if captures
        else None,
        "mean_capture_actions": fmean(row["action_count"] for row in captures)
        if captures
        else None,
        "mean_timeout_city_hp": fmean(row["city_hp"] for row in timeouts)
        if timeouts
        else None,
        "invalid_actions": sum(row["invalid_actions"] for row in rows),
    }


def _group(rows: list[dict]) -> dict:
    return {
        mode: _mode_summary(
            [row for row in rows if row["deterministic"] == (mode == "deterministic")]
        )
        for mode in ("deterministic", "stochastic")
    }


@dataclass(frozen=True, slots=True)
class EA08EvaluationReport:
    split: str
    suite_digest: str
    case_digest: str
    checkpoint_sha256: str
    config: AgentConfig
    episodes: tuple[dict, ...]
    elapsed_seconds: float

    @property
    def summary(self) -> dict:
        rows = list(self.episodes)
        grouped: dict[str, dict] = {}
        for name, key in (
            ("category", lambda row: row["category"]),
            ("board", lambda row: f"{row['width']}x{row['height']}"),
            ("roster_size", lambda row: str(row["roster_size"])),
        ):
            values: dict[str, list[dict]] = defaultdict(list)
            for row in rows:
                values[key(row)].append(row)
            grouped[name] = {
                value: _group(group) for value, group in sorted(values.items())
            }
        return {"overall": _group(rows), **grouped}

    def to_dict(self) -> dict:
        return {
            "report_version": REPORT_VERSION,
            "case_bank_version": CASE_BANK_VERSION,
            "split": self.split,
            "suite_digest": self.suite_digest,
            "case_digest": self.case_digest,
            "checkpoint_sha256": self.checkpoint_sha256,
            "config": self.config.to_dict(),
            "reward_parameters": reward_parameters(self.config),
            "summary": self.summary,
            "episodes": list(self.episodes),
            "elapsed_seconds": self.elapsed_seconds,
        }


def evaluate_suite(
    policy: ModelPolicy,
    suite: EA08Suite,
    *,
    split: str = "validation",
    stochastic_samples: int = 1,
    allow_test: bool = False,
) -> EA08EvaluationReport:
    if policy.model_family != ENTITY_ATTENTION_SCORER:
        raise ValueError("EA08 evaluation requires the entity-attention model")
    if split == "test" and not allow_test:
        raise ValueError(
            "EA08 test evaluation requires explicit final-test authorization"
        )
    if split not in ("validation", "test"):
        raise ValueError("EA08 evaluation cannot consume the training split")
    cases = build_cases(suite, split, stochastic_samples=stochastic_samples)
    expected_categories = set(
        VALIDATION_CATEGORIES if split == "validation" else TEST_CATEGORIES
    )
    if {case.category for case in cases} != expected_categories:
        raise ValueError("EA08 bank categories differ from the frozen protocol")
    environment = EnvironmentSpec.ea08_fixed(split)
    env = make_environment(
        ENTITY_ATTENTION_SCORER,
        config=policy.config,
        environment=environment,
        ea08_suite=suite,
        candidate_capacity=policy.candidate_capacity,
    )
    episodes = []
    started = perf_counter()
    try:
        with (
            preserve_random_state(include_mps=policy_uses_mps(policy)),
            cpu_threads(policy.config.torch_threads),
        ):
            for case in cases:
                validate_seed(case.engine_seed)
                validate_seed(case.sampling_seed)
                seed_sampling(case.sampling_seed)
                rng = np.random.default_rng(case.sampling_seed)
                observation, info = env.reset(
                    seed=case.engine_seed,
                    options={
                        "scenario_id": case.scenario_id,
                        "engine_seed": case.engine_seed,
                    },
                )
                action_counts = CounterProxy()
                invalid_actions = 0
                for step in range(EVALUATION_ACTION_LIMIT):
                    mask = env.action_masks()
                    selected = policy.choose(
                        {name: value.copy() for name, value in observation.items()},
                        mask.copy(),
                        step=step,
                        deterministic=case.deterministic,
                        rng=rng,
                    )
                    selected = int(selected)
                    if not 0 <= selected < len(mask) or not mask[selected]:
                        raise RuntimeError("EA08 policy requested a masked action")
                    typed = env.candidate_snapshot.actions[selected]
                    action_counts.add(typed_action_kind(typed))
                    observation, _, terminated, truncated, info = env.step(selected)
                    invalid_actions += int(info["invalid_action"])
                    if truncated or invalid_actions:
                        raise RuntimeError("EA08 evaluation produced an invalid step")
                    if terminated:
                        break
                else:
                    raise RuntimeError("EA08 evaluation exceeded the action limit")
                scenario = suite.find(case.scenario_id, split)
                episodes.append(
                    {
                        **asdict(case),
                        "width": scenario.width,
                        "height": scenario.height,
                        "roster_size": len(scenario.units),
                        "outcome": info["outcome"],
                        "turn": info["turn"],
                        "action_count": info["action_count"],
                        "city_hp": info["city_hp"],
                        "alive_attackers": info["alive_attackers"],
                        "invalid_actions": invalid_actions,
                        "action_counts": action_counts.values,
                    }
                )
    finally:
        env.close()
    return EA08EvaluationReport(
        split=split,
        suite_digest=suite.digest,
        case_digest=cases_digest(cases),
        checkpoint_sha256=policy.checkpoint_identity or "in-memory",
        config=policy.config,
        episodes=tuple(episodes),
        elapsed_seconds=perf_counter() - started,
    )


class CounterProxy:
    def __init__(self) -> None:
        self.values = {kind: 0 for kind in ("move", "melee", "ranged", "end_turn")}

    def add(self, kind: str) -> None:
        self.values[kind] += 1


def selection_score(report: EA08EvaluationReport, canonical_summary: dict) -> tuple:
    """Rank retention first, then both validation questions; reject test reports."""
    if report.split != "validation":
        raise ValueError("EA08 checkpoint selection requires validation only")
    categories = report.summary["category"]
    if set(categories) != set(VALIDATION_CATEGORIES):
        raise ValueError("EA08 checkpoint selection requires both validation banks")
    canonical_gate = (
        canonical_summary["deterministic"]["capture_rate"] == 1
        and canonical_summary["stochastic"]["capture_rate"] >= 0.9
    )
    layout = categories["layout_generalization"]
    interpolation = categories["size_interpolation"]
    successes = [
        row
        for row in report.episodes
        if not row["deterministic"] and row["outcome"] == Outcome.CITY_CAPTURED.value
    ]
    return (
        int(canonical_gate),
        layout["deterministic"]["capture_rate"],
        layout["stochastic"]["capture_rate"],
        interpolation["deterministic"]["capture_rate"],
        interpolation["stochastic"]["capture_rate"],
        -fmean(row["turn"] for row in successes) if successes else -math.inf,
        -fmean(row["action_count"] for row in successes) if successes else -math.inf,
    )


def save_report(report: EA08EvaluationReport, directory: str | Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    data = report.to_dict()
    (directory / "report.json").write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return directory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate an EA08 checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--stochastic-samples", type=int, default=1)
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.split == "test" and (
            not args.final_test or args.checkpoint.name != "selected.zip"
        ):
            raise ValueError(
                "test split requires --final-test and an already selected.zip checkpoint"
            )
        if args.final_test and args.split != "test":
            raise ValueError("--final-test applies only to the test split")
        policy = ModelPolicy.load(args.checkpoint)
        if args.split == "test":
            run_directory = args.checkpoint.parent.parent
            manifest = json.loads((run_directory / "manifest.json").read_text())
            selection = json.loads((run_directory / "selection.json").read_text())
            if (
                manifest.get("status") != "complete"
                or policy.environment.mode != "ea08_train_pool"
                or selection.get("step") != policy.model.num_timesteps
            ):
                raise ValueError(
                    "final test requires a completed EA08 run's selected checkpoint"
                )
        suite = EA08Suite.load(args.suite)
        report = evaluate_suite(
            policy,
            suite,
            split=args.split,
            stochastic_samples=args.stochastic_samples,
            allow_test=args.final_test,
        )
        save_report(report, args.output)
        print(json.dumps(report.summary, indent=2, allow_nan=False))
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"EA08 evaluation error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
