"""Bounded D09/D10 reward-only continuations from a selected D08 checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from rl.baselines import ModelPolicy, cpu_threads
from rl.config import AgentConfig, validate_seed
from rl.defended_env import DefendedMixtureEnv
from rl.defended_evaluate import evaluate_bank, validate_bank
from rl.defended_suite import DefendedSuite, verify_regression_manifest
from rl.device import check_finite_training_state, resolve_device
from rl.environment_spec import EA08Suite
from rl.model import ENTITY_ATTENTION_SCORER
from rl.rewards import reward_parameters
from rl.train import training_state_identity

PRESETS = ("turn-distance-v1", "turn-units-v1", "turn-tactics-v1")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(
    *,
    checkpoint: str | Path,
    defended_suite_path: str | Path,
    ea08_suite_path: str | Path,
    output: str | Path,
    preset: str,
    seed: int,
    steps: int = 2_048,
    device: str = "mps",
) -> dict:
    """Train one ablation briefly; use the same fixed bank for every preset."""
    if preset not in PRESETS:
        raise ValueError("unsupported reward ablation preset")
    validate_seed(seed)
    device = resolve_device(device)
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((checkpoint.parent.parent / "manifest.json").read_text())
    if manifest.get("stage") != "d08-warrior" or manifest.get("seed") != seed:
        raise ValueError("reward ablation requires same-seed D08 source")
    selection = json.loads((checkpoint.parent.parent / "selection.json").read_text())
    if checkpoint.name != "selected.zip" or selection["checkpoint_sha256"] != _sha(
        checkpoint
    ):
        raise ValueError("reward ablation requires audited selected checkpoint")
    parent_config = AgentConfig.from_dict(manifest["config"])
    config = replace(parent_config, reward_preset=preset)
    rollout_size = config.n_envs * config.n_steps
    if type(steps) is not int or steps <= 0 or steps % rollout_size:
        raise ValueError("steps must be a positive multiple of rollout size")
    defended = DefendedSuite.load(defended_suite_path)
    ea08 = EA08Suite.load(ea08_suite_path)
    verify_regression_manifest(
        defended.path.with_name("regression.json"), defended, ea08
    )
    bank = json.loads(defended.path.with_name("validation_bank.json").read_text())
    validate_bank(bank, defended, ea08)
    if (
        manifest["defended_suite_digest"] != defended.digest
        or manifest["ea08_suite_digest"] != ea08.digest
        or manifest["validation_bank_digest"] != bank["digest"]
    ):
        raise ValueError("source checkpoint does not match frozen suites and bank")
    source = MaskablePPO.load(checkpoint, device="cpu")
    identity = training_state_identity(source)
    vec = DummyVecEnv(
        [
            lambda: DefendedMixtureEnv(defended, ea08, config=config)
            for _ in range(config.n_envs)
        ]
    )
    try:
        with cpu_threads(config.torch_threads):
            vec.seed(seed)
            vec.reset()
            model = MaskablePPO.load(checkpoint, env=vec, device=device, seed=seed)
            if training_state_identity(model) != identity:
                raise ValueError("reward ablation altered source weights or optimizer")
            start = model.num_timesteps
            model.learn(total_timesteps=steps, reset_num_timesteps=False)
            check_finite_training_state(model)
            if model.num_timesteps != start + steps:
                raise RuntimeError("reward ablation did not complete requested steps")
            policy = ModelPolicy(
                model,
                label=f"{preset}-seed-{seed}",
                config=config,
                model_family=ENTITY_ATTENTION_SCORER,
            )
            report = evaluate_bank(policy, defended, ea08, bank)
            output.mkdir(parents=True, exist_ok=False)
            model.save(output / "checkpoint.zip")
            checkpoint_sha = _sha(output / "checkpoint.zip")
            report["checkpoint_sha256"] = checkpoint_sha
            (output / "validation.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n"
            )
            result = {
                "version": 1,
                "stage": "d09-d10-bounded-ablation",
                "parent_checkpoint": str(checkpoint),
                "parent_sha256": _sha(checkpoint),
                "parent_optimizer_state": identity,
                "seed": seed,
                "device": device,
                "start_timesteps": start,
                "trained_steps": steps,
                "end_timesteps": model.num_timesteps,
                "config": config.to_dict(),
                "reward_parameters": reward_parameters(config),
                "checkpoint_sha256": checkpoint_sha,
                "defended_suite_digest": defended.digest,
                "ea08_suite_digest": ea08.digest,
                "validation_bank_digest": bank["digest"],
                "validation_summary": report["summary"],
            }
            (output / "manifest.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n"
            )
            return result
    finally:
        vec.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--defended-suite", type=Path, required=True)
    parser.add_argument("--ea08-suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preset", choices=PRESETS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=2_048)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args(argv)
    result = run(
        checkpoint=args.checkpoint,
        defended_suite_path=args.defended_suite,
        ea08_suite_path=args.ea08_suite,
        output=args.output,
        preset=args.preset,
        seed=args.seed,
        steps=args.steps,
        device=args.device,
    )
    print(
        json.dumps(
            {
                "preset": result["reward_parameters"]["preset"],
                "steps": result["trained_steps"],
                "capture": result["validation_summary"]["family"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
