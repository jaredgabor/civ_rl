"""Bounded EA06 smoke training and isolated CPU resource profiling."""

from __future__ import annotations

import argparse
import json
import math
import platform
import resource
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from engine.scenarios import (
    CityPlacement,
    InitialSiegeScenario,
    ScenarioSpec,
    UnitPlacement,
)
from engine.types import Feature, Owner, Terrain, UnitKind
from rl.baselines import cpu_threads
from rl.config import AgentConfig
from rl.entity_env import EntityCivSiegeEnv
from rl.model import ENTITY_ATTENTION_SCORER, make_model, model_metadata

PREFLIGHT_VERSION = 1
CASES = ("canonical-6x6", "maximum-12x12")


def maximum_entity_scenario() -> ScenarioSpec:
    """Largest board and roster accepted by entity schema v1.

    The initial decision has more than 115 candidates. Profiling uses a bounded
    smoke trace rather than running this scenario to episode termination.
    """
    positions = tuple((row, col) for row in (1, 3, 5, 7) for col in (1, 3, 5, 7, 9))
    kinds = (UnitKind.WARRIOR, UnitKind.SLINGER, UnitKind.ARCHER)
    return ScenarioSpec(
        name="entity-preflight-maximum",
        version=1,
        width=12,
        height=12,
        units=tuple(
            UnitPlacement(Owner.ATTACKER, kinds[index % len(kinds)], position)
            for index, position in enumerate(positions)
        ),
        cities=(CityPlacement(Owner.DEFENDER, (11, 11)),),
        terrain=((int(Terrain.PLAINS),) * 12,) * 12,
        features=((int(Feature.NONE),) * 12,) * 12,
        turn_limit=20,
    )


def scenario_for_case(case: str) -> ScenarioSpec:
    if case == "canonical-6x6":
        return InitialSiegeScenario()
    if case == "maximum-12x12":
        return maximum_entity_scenario()
    raise ValueError(f"unknown EA06 profile case: {case}")


def _array_bytes(value: object) -> int:
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, dict):
        return sum(_array_bytes(item) for item in value.values())
    return 0


def _peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)


@dataclass(frozen=True, slots=True)
class ProfileResult:
    case: str
    board: tuple[int, int]
    units: int
    cities: int
    opening_state_tokens: int
    opening_candidates: int
    observation_bytes: int
    rollout_buffer_bytes: int
    rollout_actions: int
    optimizer_updates: int
    rollout_seconds: float
    update_seconds: float
    evaluation_steps: int
    evaluation_seconds: float
    evaluation_actions_per_second: float
    total_smoke_seconds: float
    peak_rss_bytes: int
    incremental_peak_rss_bytes: int
    invalid_actions: int
    changed_parameter_tensors: int
    parameter_tensors: int
    finite_parameters: bool
    finite_training_diagnostics: bool
    training_diagnostics: dict[str, float]

    def to_dict(self) -> dict:
        result = asdict(self)
        result["board"] = list(self.board)
        return result


def profile_case(
    case: str,
    *,
    steps: int = 128,
    batch_size: int = 64,
    epochs: int = 10,
    evaluation_steps: int = 32,
    seed: int = 60_600,
) -> ProfileResult:
    """Run one isolated real PPO rollout/update plus stepped evaluation."""
    if any(
        type(value) is not int or value <= 0
        for value in (steps, batch_size, epochs, evaluation_steps)
    ):
        raise ValueError("profile sizes must be positive integers")
    if steps % batch_size:
        raise ValueError("profile batch size must divide rollout steps")
    scenario = scenario_for_case(case)
    config = replace(
        AgentConfig(),
        n_envs=1,
        n_steps=steps,
        batch_size=batch_size,
        n_epochs=epochs,
        torch_threads=1,
    )
    baseline_rss = _peak_rss_bytes()
    env = EntityCivSiegeEnv(scenario=scenario, config=config)
    evaluation_env = EntityCivSiegeEnv(scenario=scenario, config=config)
    try:
        opening, _ = env.reset(seed=seed)
        opening_candidates = env.candidate_snapshot.candidate_count
        opening_state_tokens = int(
            1
            + opening["tile_mask"].sum()
            + opening["unit_mask"].sum()
            + opening["city_mask"].sum()
        )
        observation_bytes = _array_bytes(opening)
        with cpu_threads(config.torch_threads):
            model = make_model(
                ENTITY_ATTENTION_SCORER,
                env,
                config=config,
                seed=seed,
            )
            before = [
                parameter.detach().clone() for parameter in model.policy.parameters()
            ]
            rollout_seconds = 0.0
            update_seconds = 0.0
            original_collect = model.collect_rollouts
            original_train = model.train

            def timed_collect(*args, **kwargs):
                nonlocal rollout_seconds
                started = perf_counter()
                result = original_collect(*args, **kwargs)
                rollout_seconds += perf_counter() - started
                return result

            def timed_train(*args, **kwargs):
                nonlocal update_seconds
                started = perf_counter()
                result = original_train(*args, **kwargs)
                update_seconds += perf_counter() - started
                return result

            model.collect_rollouts = timed_collect
            model.train = timed_train
            smoke_started = perf_counter()
            model.learn(total_timesteps=steps)
            total_smoke_seconds = perf_counter() - smoke_started
            rollout_buffer_bytes = _array_bytes(model.rollout_buffer.observations)
            rollout_buffer_bytes += _array_bytes(model.rollout_buffer.action_masks)
            rollout_buffer_bytes += sum(
                _array_bytes(getattr(model.rollout_buffer, name))
                for name in (
                    "actions",
                    "rewards",
                    "returns",
                    "episode_starts",
                    "values",
                    "log_probs",
                    "advantages",
                )
            )
            changed = sum(
                not torch.equal(old, new)
                for old, new in zip(before, model.policy.parameters(), strict=True)
            )
            finite_parameters = all(
                torch.isfinite(parameter).all().item()
                for parameter in model.policy.parameters()
            )
            diagnostic_names = (
                "train/approx_kl",
                "train/clip_fraction",
                "train/entropy_loss",
                "train/explained_variance",
                "train/loss",
                "train/policy_gradient_loss",
                "train/value_loss",
            )
            diagnostics = {
                name: float(model.logger.name_to_value[name])
                for name in diagnostic_names
                if name in model.logger.name_to_value
            }
            finite_diagnostics = bool(diagnostics) and all(
                math.isfinite(value) for value in diagnostics.values()
            )

            observation, _ = evaluation_env.reset(seed=seed + 1)
            invalid_actions = 0
            evaluation_started = perf_counter()
            for index in range(evaluation_steps):
                mask = evaluation_env.action_masks()
                action, _ = model.predict(
                    observation, action_masks=mask, deterministic=True
                )
                observation, _, terminated, truncated, info = evaluation_env.step(
                    int(np.asarray(action).item())
                )
                invalid_actions += int(info["invalid_action"])
                if truncated:
                    raise RuntimeError("EA06 evaluation unexpectedly truncated")
                if terminated and index + 1 < evaluation_steps:
                    observation, _ = evaluation_env.reset(seed=seed + 2 + index)
            evaluation_seconds_actual = perf_counter() - evaluation_started
        peak_rss = _peak_rss_bytes()
        return ProfileResult(
            case=case,
            board=(scenario.width, scenario.height),
            units=len(scenario.units),
            cities=len(scenario.cities),
            opening_state_tokens=opening_state_tokens,
            opening_candidates=opening_candidates,
            observation_bytes=observation_bytes,
            rollout_buffer_bytes=rollout_buffer_bytes,
            rollout_actions=steps,
            optimizer_updates=model._n_updates,
            rollout_seconds=rollout_seconds,
            update_seconds=update_seconds,
            evaluation_steps=evaluation_steps,
            evaluation_seconds=evaluation_seconds_actual,
            evaluation_actions_per_second=evaluation_steps / evaluation_seconds_actual,
            total_smoke_seconds=total_smoke_seconds,
            peak_rss_bytes=peak_rss,
            incremental_peak_rss_bytes=max(0, peak_rss - baseline_rss),
            invalid_actions=invalid_actions,
            changed_parameter_tensors=changed,
            parameter_tensors=len(before),
            finite_parameters=finite_parameters,
            finite_training_diagnostics=finite_diagnostics,
            training_diagnostics=diagnostics,
        )
    finally:
        evaluation_env.close()
        env.close()


def _worker_command(args, case: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "rl.entity_preflight",
        "--worker",
        case,
        "--steps",
        str(args.steps),
        "--batch-size",
        str(args.batch_size),
        "--epochs",
        str(args.epochs),
        "--evaluation-steps",
        str(args.evaluation_steps),
        "--seed",
        str(args.seed),
    ]


def run_preflight(args) -> dict:
    results = []
    for case in CASES:
        completed = subprocess.run(
            _worker_command(args, case),
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode:
            raise RuntimeError(
                f"EA06 {case} worker failed:\n{completed.stdout}{completed.stderr}"
            )
        results.append(json.loads(completed.stdout))
    return {
        "preflight_version": PREFLIGHT_VERSION,
        "model_family": ENTITY_ATTENTION_SCORER,
        "attention_execution": "valid-row-compaction-v1",
        "model": model_metadata(ENTITY_ATTENTION_SCORER),
        "profile_config": {
            "n_envs": 1,
            "n_steps": args.steps,
            "batch_size": args.batch_size,
            "n_epochs": args.epochs,
            "evaluation_steps": args.evaluation_steps,
            "torch_threads": 1,
            "seed": args.seed,
        },
        "platform": {
            "python": platform.python_version(),
            "system": platform.platform(),
            "torch": torch.__version__,
            "processor": platform.processor(),
        },
        "cases": results,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the bounded EA06 preflight")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--evaluation-steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=60_600)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.worker:
        print(
            json.dumps(
                profile_case(
                    args.worker,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    epochs=args.epochs,
                    evaluation_steps=args.evaluation_steps,
                    seed=args.seed,
                ).to_dict(),
                allow_nan=False,
            )
        )
        return 0
    if args.output is None:
        raise SystemExit("--output is required")
    report = run_preflight(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
