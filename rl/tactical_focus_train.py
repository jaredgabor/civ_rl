"""Continue an entity policy on one tactical drill using the v4 suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from rl.baselines import ModelPolicy, cpu_threads
from rl.config import AgentConfig, validate_seed
from rl.d12_train import ACCEPTED_TACTICAL_DIGEST, REWARD_PRESET
from rl.device import DEVICE_CHOICES, check_finite_training_state, resolve_device
from rl.entity_env import entity_contract_versions
from rl.model import ENTITY_ATTENTION_SCORER
from rl.rewards import reward_parameters
from rl.tactical_evaluate import evaluate_tactical
from rl.tactical_scenarios import (
    BALANCED_SUITE_VERSION,
    TACTICS,
    TacticalEnv,
    TacticalSuite,
)
from rl.train import training_state_identity

RUN_VERSION = 1
STAGE = "tactical-focus"
DEFAULT_LEARNING_RATE = 1e-4
ROLLOUT_SIZE = AgentConfig().n_envs * AgentConfig().n_steps


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _parent(
    checkpoint: Path, seed: int, suite: TacticalSuite, tactic: str
) -> tuple[AgentConfig, dict]:
    directory = checkpoint.parent.parent
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("seed") != seed or manifest.get("status") not in (
        "running",
        "complete",
    ):
        raise ValueError("tactical parent must be a saved run of the same seed")
    if manifest.get("contract_versions") != entity_contract_versions():
        raise ValueError("tactical parent observation contract differs")
    config = AgentConfig.from_dict(manifest["config"])
    if config.reward_preset != REWARD_PRESET or manifest.get(
        "reward_parameters"
    ) != reward_parameters(config):
        raise ValueError("tactical parent reward contract differs")
    identity = _sha(checkpoint)
    if manifest.get("stage") == "d12-tactical":
        if manifest["status"] != "complete":
            raise ValueError("D12 parent must be complete")
        if (
            checkpoint.name != "selected.zip"
            or manifest.get("tactical_suite_digest") != ACCEPTED_TACTICAL_DIGEST
        ):
            raise ValueError("start from the selected pre-expanded D12 checkpoint")
        receipt = json.loads((directory / "selection.json").read_text())
        expected_step = receipt.get("step")
        expected_sha = receipt.get("checkpoint_sha256")
    elif manifest.get("stage") == STAGE:
        if (
            manifest.get("tactic") != tactic
            or manifest.get("suite_digest") != suite.digest
        ):
            raise ValueError("tactical focus parent differs from the requested task")
        if checkpoint.name == "selected.zip":
            receipt = json.loads((directory / "selection.json").read_text())
            expected_step = receipt.get("step")
            expected_sha = receipt.get("checkpoint_sha256")
        elif checkpoint.name == "latest.zip":
            expected_step = manifest.get("latest_checkpoint_step")
            expected_sha = manifest.get("latest_checkpoint_sha256")
        else:
            raise ValueError("continue from selected.zip or latest.zip")
    else:
        raise ValueError("tactical focus requires a D12 or same-task parent")
    if identity != expected_sha:
        raise ValueError("tactical parent checkpoint differs from its receipt")
    source = MaskablePPO.load(checkpoint, device="cpu")
    if source.num_timesteps != expected_step:
        raise ValueError("tactical parent step differs from its receipt")
    return config, {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": identity,
        "manifest_sha256": _sha(directory / "manifest.json"),
        "stage": manifest["stage"],
        "step": expected_step,
        "training_state": training_state_identity(source),
    }


def _score(report: dict, tactic: str) -> tuple[int, int, int]:
    row = report["summary"][tactic]
    deterministic = row["deterministic"]["captures"]
    stochastic = row["stochastic"]["captures"]
    return (deterministic + stochastic, deterministic, stochastic)


class _Monitor(BaseCallback):
    def __init__(
        self,
        directory: Path,
        suite: TacticalSuite,
        tactic: str,
        config: AgentConfig,
        manifest: dict,
        eval_every: int,
    ) -> None:
        super().__init__()
        self.directory = directory
        self.suite = suite
        self.tactic = tactic
        self.config = config
        self.manifest = manifest
        self.eval_every = eval_every
        self.next_eval = 0
        self.history: list[dict] = []
        self.best_score: tuple[int, int, int] | None = None

    def _on_step(self) -> bool:
        # Wait one vector step beyond the boundary so the preceding PPO update is applied.
        if self.model.num_timesteps >= self.next_eval + self.model.n_envs:
            self.evaluate()
            self.next_eval += self.eval_every
        return True

    def evaluate(self, *, initial: bool = False) -> None:
        step = self.model.num_timesteps
        check_finite_training_state(self.model)
        latest = self.directory / "checkpoints" / "latest.zip"
        self.model.save(latest)
        identity = _sha(latest)
        self.manifest.update(
            latest_checkpoint_step=step, latest_checkpoint_sha256=identity
        )
        _write(self.directory / "manifest.json", self.manifest)
        policy = ModelPolicy(
            self.model,
            label=f"{self.tactic}-step-{step}",
            config=self.config,
            model_family=ENTITY_ATTENTION_SCORER,
            checkpoint_identity=identity,
        )
        validation = evaluate_tactical(
            policy, self.suite, split="validation", tactic=self.tactic
        )
        score = _score(validation, self.tactic)
        selected = initial or self.best_score is None or score > self.best_score
        report = {
            "version": RUN_VERSION,
            "step": step,
            "checkpoint_sha256": identity,
            "suite_digest": self.suite.digest,
            "tactic": self.tactic,
            "validation": validation,
            "selection_score": list(score),
            "selected": selected,
        }
        path = self.directory / "validation" / f"step-{step:09d}.json"
        _write(path, report)
        if selected:
            self.best_score = score
            shutil.copy2(latest, self.directory / "checkpoints" / "selected.zip")
            _write(
                self.directory / "selection.json",
                {
                    "step": step,
                    "score": list(score),
                    "report": str(path),
                    "checkpoint_sha256": identity,
                },
            )
        self.history.append({"step": step, "report": str(path), "selected": selected})
        _write(self.directory / "manifest.json", self.manifest)
        print(
            json.dumps(
                {
                    "validation_step": step,
                    "tactic": self.tactic,
                    "captures": {
                        "deterministic": score[1],
                        "stochastic": score[2],
                    },
                    "selected": selected,
                }
            ),
            flush=True,
        )


def _setup(
    seed: int,
    checkpoint: str | Path,
    suite_path: str | Path,
    tactic: str,
    learning_rate: float,
    device: str,
) -> tuple[Path, TacticalSuite, AgentConfig, dict, str, DummyVecEnv, MaskablePPO]:
    validate_seed(seed)
    if tactic not in TACTICS:
        raise ValueError("unknown tactical tactic")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning rate must be finite and positive")
    device = resolve_device(device)
    checkpoint = Path(checkpoint).resolve()
    suite = TacticalSuite.load(suite_path)
    if suite.version != BALANCED_SUITE_VERSION:
        raise ValueError("tactical focus requires the 400-case v4 suite")
    source_config, parent = _parent(checkpoint, seed, suite, tactic)
    config = replace(source_config, learning_rate=learning_rate)
    validate_seed(seed + config.n_envs - 1)
    vec = DummyVecEnv(
        [
            lambda: TacticalEnv(suite, split="train", tactic=tactic, config=config)
            for _ in range(config.n_envs)
        ]
    )
    try:
        with cpu_threads(config.torch_threads):
            vec.seed(seed)
            observations = vec.reset()
            if any(info["tactical_tactic"] != tactic for info in vec.reset_infos):
                raise ValueError("tactical reset sampled another tactic")
            model = MaskablePPO.load(checkpoint, env=vec, device=device, seed=seed)
            if training_state_identity(model) != parent["training_state"]:
                raise ValueError("tactical attachment changed policy or optimizer")
            if not model.observation_space.contains(
                {name: value[0] for name, value in observations.items()}
            ):
                raise ValueError("tactical observation exceeds parent policy space")
            model.learning_rate = learning_rate
            model._setup_lr_schedule()
            for group in model.policy.optimizer.param_groups:
                group["lr"] = learning_rate
            return checkpoint, suite, config, parent, device, vec, model
    except BaseException:
        vec.close()
        raise


def preflight(
    *,
    seed: int,
    checkpoint: str | Path,
    suite_path: str | Path,
    tactic: str = "heal",
    learning_rate: float = DEFAULT_LEARNING_RATE,
    device: str = "cpu",
) -> dict:
    """Check source, suite, and policy compatibility without writing a run."""
    source, suite, config, parent, device, vec, model = _setup(
        seed, checkpoint, suite_path, tactic, learning_rate, device
    )
    try:
        return {
            "seed": seed,
            "source_checkpoint": str(source),
            "source_step": model.num_timesteps,
            "source_stage": parent["stage"],
            "suite_digest": suite.digest,
            "tactic": tactic,
            "train_cases": sum(
                case.tactic == tactic for case in suite.for_split("train")
            ),
            "validation_cases": sum(
                case.tactic == tactic for case in suite.for_split("validation")
            ),
            "learning_rate": config.learning_rate,
            "optimizer_loaded_intact": True,
            "device": device,
        }
    finally:
        vec.close()


def train(
    *,
    seed: int,
    checkpoint: str | Path,
    output: str | Path,
    suite_path: str | Path,
    tactic: str = "heal",
    steps: int,
    eval_every: int,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    device: str = "cpu",
) -> dict:
    if type(steps) is not int or steps <= 0 or steps % ROLLOUT_SIZE:
        raise ValueError(f"steps must be a positive multiple of {ROLLOUT_SIZE}")
    if type(eval_every) is not int or eval_every <= 0 or eval_every % ROLLOUT_SIZE:
        raise ValueError(f"eval-every must be a positive multiple of {ROLLOUT_SIZE}")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    source, suite, config, parent, device, vec, model = _setup(
        seed, checkpoint, suite_path, tactic, learning_rate, device
    )
    started = perf_counter()
    try:
        with cpu_threads(config.torch_threads):
            output.mkdir(parents=True, exist_ok=False)
            (output / "checkpoints").mkdir()
            (output / "validation").mkdir()
            model.set_logger(configure(str(output / "logs"), ["csv", "tensorboard"]))
            model.save(output / "checkpoints" / "initial.zip")
            manifest = {
                "version": RUN_VERSION,
                "stage": STAGE,
                "status": "running",
                "seed": seed,
                "tactic": tactic,
                "suite_path": str(Path(suite_path).resolve()),
                "suite_digest": suite.digest,
                "parent": parent,
                "source_checkpoint": str(source),
                "start_timesteps": model.num_timesteps,
                "requested_steps": steps,
                "eval_every": eval_every,
                "config": config.to_dict(),
                "reward_parameters": reward_parameters(config),
                "contract_versions": entity_contract_versions(),
                "device": device,
            }
            _write(output / "manifest.json", manifest)
            monitor = _Monitor(output, suite, tactic, config, manifest, eval_every)
            monitor.init_callback(model)
            monitor.evaluate(initial=True)
            monitor.next_eval = model.num_timesteps + eval_every
            model.learn(
                total_timesteps=steps, reset_num_timesteps=False, callback=monitor
            )
            if monitor.history[-1]["step"] != model.num_timesteps:
                monitor.evaluate()
            manifest.update(
                status="complete",
                end_timesteps=model.num_timesteps,
                trained_steps=model.num_timesteps - manifest["start_timesteps"],
                elapsed_seconds=perf_counter() - started,
                history=monitor.history,
            )
            _write(output / "manifest.json", manifest)
            return manifest
    finally:
        vec.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--tactic", choices=TACTICS, default="heal")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--eval-every", type=int, default=12_288)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="cpu")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    if args.preflight:
        print(
            json.dumps(
                preflight(
                    seed=args.seed,
                    checkpoint=args.checkpoint,
                    suite_path=args.suite,
                    tactic=args.tactic,
                    learning_rate=args.learning_rate,
                    device=args.device,
                ),
                indent=2,
            )
        )
        return 0
    if args.output is None or args.steps is None:
        parser.error("training requires --output and --steps")
    result = train(
        seed=args.seed,
        checkpoint=args.checkpoint,
        output=args.output,
        suite_path=args.suite,
        tactic=args.tactic,
        steps=args.steps,
        eval_every=args.eval_every,
        learning_rate=args.learning_rate,
        device=args.device,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "trained_steps": result["trained_steps"],
                "end_timesteps": result["end_timesteps"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
