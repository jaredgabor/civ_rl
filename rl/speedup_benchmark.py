"""Bounded D08 rollout/update benchmark for vector and device choices."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import resource
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3 import __version__ as sb3_version
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from rl.baselines import cpu_threads
from rl.config import AgentConfig, validate_seed
from rl.defended_env import DefendedMixtureEnv
from rl.defended_suite import DefendedSuite
from rl.environment_spec import EA08Suite
from rl.train import training_state_identity

BENCHMARK_VERSION = 1
VECTOR_CHOICES = ("dummy", "subproc")
DEVICE_CHOICES = ("cpu", "mps")


def _peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)


class BenchmarkEnv(DefendedMixtureEnv):
    def benchmark_peak_rss_bytes(self) -> int:
        return _peak_rss_bytes()


class InvalidActionGuard(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.invalid_actions = 0

    def _on_step(self) -> bool:
        self.invalid_actions += sum(
            int(info.get("invalid_action", False)) for info in self.locals["infos"]
        )
        if self.invalid_actions:
            raise RuntimeError("benchmark policy requested an invalid action")
        return True


def benchmark(
    *,
    checkpoint: Path,
    defended_suite: Path,
    ea08_suite: Path,
    seed: int,
    vector: str,
    device: str = "cpu",
    warmup_rollouts: int,
    timed_rollouts: int,
) -> dict:
    """Resume a disposable model and time real D08 rollouts and PPO updates."""
    validate_seed(seed)
    if vector not in VECTOR_CHOICES:
        raise ValueError(f"vector must be one of {VECTOR_CHOICES}")
    if device not in DEVICE_CHOICES:
        raise ValueError(f"device must be one of {DEVICE_CHOICES}")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS device is unavailable to this process")
    if type(warmup_rollouts) is not int or warmup_rollouts < 0:
        raise ValueError("warmup_rollouts must be a nonnegative integer")
    if type(timed_rollouts) is not int or timed_rollouts <= 0:
        raise ValueError("timed_rollouts must be a positive integer")
    for path in (checkpoint, defended_suite, ea08_suite):
        if not path.is_file():
            raise FileNotFoundError(path)
    checkpoint = checkpoint.resolve()
    defended_suite = defended_suite.resolve()
    ea08_suite = ea08_suite.resolve()
    manifest = json.loads((checkpoint.parent.parent / "manifest.json").read_text())
    if manifest.get("stage") != "d08-warrior":
        raise ValueError("benchmark requires a D08 warrior checkpoint")
    config = AgentConfig.from_dict(manifest["config"])
    validate_seed(seed + config.n_envs - 1)

    suite_started = perf_counter()
    defended = DefendedSuite.load(defended_suite)
    ea08 = EA08Suite.load(ea08_suite)
    suite_load_seconds = perf_counter() - suite_started
    if (
        defended.digest != manifest["defended_suite_digest"]
        or ea08.digest != manifest["ea08_suite_digest"]
    ):
        raise ValueError("benchmark suites differ from the D08 checkpoint")
    started = perf_counter()
    factory = partial(BenchmarkEnv, defended, ea08, config=config)
    environment_fns = [factory for _ in range(config.n_envs)]
    if vector == "dummy":
        vec = DummyVecEnv(environment_fns)
    else:
        vec = SubprocVecEnv(environment_fns, start_method="spawn")
    environment_startup_seconds = perf_counter() - started
    try:
        with cpu_threads(config.torch_threads):
            observed_mps_allocated_max_bytes = 0
            observed_mps_driver_max_bytes = 0

            def synchronize() -> None:
                if device == "mps":
                    torch.mps.synchronize()

            def sample_mps_memory() -> None:
                nonlocal observed_mps_allocated_max_bytes
                nonlocal observed_mps_driver_max_bytes
                if device == "mps":
                    observed_mps_allocated_max_bytes = max(
                        observed_mps_allocated_max_bytes,
                        torch.mps.current_allocated_memory(),
                    )
                    observed_mps_driver_max_bytes = max(
                        observed_mps_driver_max_bytes,
                        torch.mps.driver_allocated_memory(),
                    )

            vec.seed(seed)
            vec.reset()
            loading_started = perf_counter()
            model = MaskablePPO.load(checkpoint, env=vec, device=device, seed=seed)
            synchronize()
            model_load_seconds = perf_counter() - loading_started
            sample_mps_memory()
            guard = InvalidActionGuard()
            rollout_size = config.n_envs * config.n_steps
            if warmup_rollouts:
                warmup_started = perf_counter()
                model.learn(
                    total_timesteps=warmup_rollouts * rollout_size,
                    callback=guard,
                    reset_num_timesteps=False,
                )
                synchronize()
                warmup_seconds = perf_counter() - warmup_started
                sample_mps_memory()
            else:
                warmup_seconds = 0.0

            rollout_seconds = 0.0
            update_seconds = 0.0
            rollout_count = 0
            update_count = 0
            original_collect = model.collect_rollouts
            original_train = model.train

            def timed_collect(*args, **kwargs):
                nonlocal rollout_seconds, rollout_count
                begun = perf_counter()
                try:
                    return original_collect(*args, **kwargs)
                finally:
                    synchronize()
                    rollout_seconds += perf_counter() - begun
                    rollout_count += 1
                    sample_mps_memory()

            def timed_train(*args, **kwargs):
                nonlocal update_seconds, update_count
                begun = perf_counter()
                try:
                    return original_train(*args, **kwargs)
                finally:
                    synchronize()
                    update_seconds += perf_counter() - begun
                    update_count += 1
                    sample_mps_memory()

            model.collect_rollouts = timed_collect
            model.train = timed_train
            before_steps = model.num_timesteps
            before_updates = model._n_updates
            timed_started = perf_counter()
            model.learn(
                total_timesteps=timed_rollouts * rollout_size,
                callback=guard,
                reset_num_timesteps=False,
            )
            synchronize()
            timed_seconds = perf_counter() - timed_started
            actions = model.num_timesteps - before_steps
            optimizer_updates = model._n_updates - before_updates
            if actions != timed_rollouts * rollout_size:
                raise RuntimeError("benchmark action count differs from requested size")
            if rollout_count != timed_rollouts or update_count != timed_rollouts:
                raise RuntimeError("benchmark did not run the expected PPO cycles")
            if not all(
                torch.isfinite(parameter).all().item()
                for parameter in model.policy.parameters()
            ):
                raise RuntimeError("benchmark produced nonfinite parameters")
            diagnostics = {
                key: float(value)
                for key, value in model.logger.name_to_value.items()
                if key.startswith("train/") and type(value) in (int, float)
            }
            if any(not math.isfinite(value) for value in diagnostics.values()):
                raise RuntimeError("benchmark produced nonfinite PPO diagnostics")
            identity = training_state_identity(model)
            parent_peak = _peak_rss_bytes()
            worker_peaks = (
                [int(value) for value in vec.env_method("benchmark_peak_rss_bytes")]
                if vector == "subproc"
                else []
            )
            return {
                "version": BENCHMARK_VERSION,
                "status": "complete",
                "vector": vector,
                "device": device,
                "seed": seed,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": hashlib.sha256(
                    checkpoint.read_bytes()
                ).hexdigest(),
                "defended_suite": str(defended_suite),
                "ea08_suite": str(ea08_suite),
                "config": asdict(config),
                "platform": {
                    "python": platform.python_version(),
                    "system": platform.platform(),
                    "torch": torch.__version__,
                    "stable_baselines3": sb3_version,
                },
                "warmup_rollouts": warmup_rollouts,
                "warmup_seconds": warmup_seconds,
                "timed_rollouts": timed_rollouts,
                "timed_actions": actions,
                "timed_seconds": timed_seconds,
                "actions_per_second": actions / timed_seconds,
                "rollout_seconds": rollout_seconds,
                "update_seconds": update_seconds,
                "other_seconds": timed_seconds - rollout_seconds - update_seconds,
                "environment_startup_seconds": environment_startup_seconds,
                "suite_load_seconds": suite_load_seconds,
                "model_load_seconds": model_load_seconds,
                "optimizer_updates": optimizer_updates,
                "invalid_actions": guard.invalid_actions,
                "parent_peak_rss_bytes": parent_peak,
                "worker_peak_rss_bytes": worker_peaks,
                "rss_upper_bound_bytes": parent_peak + sum(worker_peaks),
                "observed_mps_allocated_max_bytes": observed_mps_allocated_max_bytes,
                "observed_mps_driver_max_bytes": observed_mps_driver_max_bytes,
                "training_state_identity": identity,
                "diagnostics": diagnostics,
            }
    finally:
        vec.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--defended-suite", type=Path, required=True)
    parser.add_argument("--ea08-suite", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=40_600)
    parser.add_argument("--vector", choices=VECTOR_CHOICES, required=True)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="cpu")
    parser.add_argument("--warmup-rollouts", type=int, default=1)
    parser.add_argument("--timed-rollouts", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    report = benchmark(
        checkpoint=args.checkpoint,
        defended_suite=args.defended_suite,
        ea08_suite=args.ea08_suite,
        seed=args.seed,
        vector=args.vector,
        device=args.device,
        warmup_rollouts=args.warmup_rollouts,
        timed_rollouts=args.timed_rollouts,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
