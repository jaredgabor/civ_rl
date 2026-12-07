"""Advance one policy through tactical drills with automatic validation gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from rl.baselines import ModelPolicy, cpu_threads
from rl.config import AgentConfig, validate_seed
from rl.device import DEVICE_CHOICES, check_finite_training_state, resolve_device
from rl.entity_env import entity_contract_versions
from rl.model import ENTITY_ATTENTION_SCORER
from rl.rewards import reward_parameters
from rl.tactical_evaluate import evaluate_tactical
from rl.tactical_focus_train import _parent as focus_parent
from rl.tactical_focus_train import _sha, _write
from rl.tactical_scenarios import BALANCED_SUITE_VERSION, TacticalEnv, TacticalSuite
from rl.train import training_state_identity

RUN_VERSION = 1
STAGE = "tactical-curriculum"
STAGES = ("finish", "concentrate_city", "concentrate_defender")
PRIOR_TACTICS = ("heal", "finish", "concentrate_city")
ROLLOUT_SIZE = AgentConfig().n_envs * AgentConfig().n_steps
DEFAULT_MAX_STEPS = 245_760
DEFAULT_EVAL_EVERY = 12_288


def mixture_for(tactic: str) -> dict[str, float]:
    if tactic not in STAGES:
        raise ValueError("unknown curriculum stage")
    earlier = PRIOR_TACTICS[: STAGES.index(tactic) + 1]
    return {**dict.fromkeys(earlier, 0.1), tactic: 1.0 - 0.1 * len(earlier)}


def active_tactics(tactic: str) -> tuple[str, ...]:
    if tactic not in STAGES:
        raise ValueError("unknown curriculum stage")
    return (*PRIOR_TACTICS[: STAGES.index(tactic) + 1], tactic)


def _heal_parent(
    checkpoint: Path, seed: int, suite: TacticalSuite
) -> tuple[AgentConfig, dict]:
    manifest = json.loads((checkpoint.parent.parent / "manifest.json").read_text())
    # A focus run may be interrupted after selecting a perfect checkpoint.
    # Its selected checkpoint and receipt remain valid even when the run
    # manifest still says "running".
    if manifest.get("status") not in ("running", "complete"):
        raise ValueError("heal source must be a saved focus run")
    config, parent = focus_parent(checkpoint, seed, suite, "heal")
    if manifest.get("stage") != "tactical-focus" or checkpoint.name != "selected.zip":
        raise ValueError("curriculum requires the selected heal focus checkpoint")
    receipt = json.loads((checkpoint.parent.parent / "selection.json").read_text())
    if receipt.get("score") != [40, 20, 20]:
        raise ValueError("selected heal checkpoint must pass 20/20 in both modes")
    return config, parent


def _counts(report: dict, tactic: str) -> dict[str, int]:
    row = report["summary"][tactic]
    if any(row[mode]["cases"] != 20 for mode in ("deterministic", "stochastic")):
        raise ValueError("curriculum validation requires 20 cases per tactic")
    return {mode: row[mode]["captures"] for mode in ("deterministic", "stochastic")}


def _passes(counts: dict[str, dict[str, int]], threshold: int) -> bool:
    return all(
        captures >= threshold for row in counts.values() for captures in row.values()
    )


def _stage_summary(directory: Path, manifest: dict) -> dict:
    checkpoint = directory / "checkpoints" / "latest.zip"
    if _sha(checkpoint) != manifest.get("latest_checkpoint_sha256"):
        raise ValueError("curriculum stage checkpoint differs from its receipt")
    return {
        "tactic": manifest["tactic"],
        "status": manifest["status"],
        "reason": manifest["completion_reason"],
        "step": manifest["end_timesteps"],
        "trained_steps": manifest["trained_steps"],
        "counts": manifest["final_counts"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": manifest["latest_checkpoint_sha256"],
    }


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
        self.history = list(manifest.get("history", []))
        self.perfect_streak = manifest.get("perfect_streak", 0)
        self.early_stopped = False

    def _on_step(self) -> bool:
        # The extra vector step lets the previous rollout's PPO update finish.
        if self.model.num_timesteps >= self.next_eval + self.model.n_envs:
            self.evaluate()
            self.next_eval += self.eval_every
            if self.perfect_streak >= 2:
                self.early_stopped = True
                return False
        return True

    def evaluate(self, *, initial: bool = False) -> None:
        step = self.model.num_timesteps
        check_finite_training_state(self.model)
        latest = self.directory / "checkpoints" / "latest.zip"
        self.model.save(latest)
        identity = _sha(latest)
        policy = ModelPolicy(
            self.model,
            label=f"curriculum-{self.tactic}-{step}",
            config=self.config,
            model_family=ENTITY_ATTENTION_SCORER,
            checkpoint_identity=identity,
        )
        reports = {
            name: evaluate_tactical(policy, self.suite, tactic=name)
            for name in active_tactics(self.tactic)
        }
        counts = {name: _counts(report, name) for name, report in reports.items()}
        perfect = _passes(counts, 20)
        self.perfect_streak = self.perfect_streak + 1 if perfect and not initial else 0
        report = {
            "version": RUN_VERSION,
            "step": step,
            "checkpoint_sha256": identity,
            "tactic": self.tactic,
            "mixture": mixture_for(self.tactic),
            "counts": counts,
            "all_perfect": perfect,
            "perfect_streak": self.perfect_streak,
            "reports": reports,
        }
        path = self.directory / "validation" / f"step-{step:09d}.json"
        _write(path, report)
        self.history.append(
            {
                "step": step,
                "report": str(path),
                "counts": counts,
                "perfect_streak": self.perfect_streak,
            }
        )
        self.manifest.update(
            latest_checkpoint_step=step,
            latest_checkpoint_sha256=identity,
            perfect_streak=self.perfect_streak,
            history=self.history,
        )
        _write(self.directory / "manifest.json", self.manifest)
        print(
            json.dumps(
                {
                    "stage": self.tactic,
                    "validation_step": step,
                    "counts": counts,
                    "perfect_streak": self.perfect_streak,
                }
            ),
            flush=True,
        )


def _sources(
    *, seed: int, checkpoint: str | Path, suite_path: str | Path, device: str
) -> tuple[Path, TacticalSuite, AgentConfig, dict, str]:
    validate_seed(seed)
    device = resolve_device(device)
    checkpoint = Path(checkpoint).resolve()
    suite = TacticalSuite.load(suite_path)
    if suite.version != BALANCED_SUITE_VERSION:
        raise ValueError("curriculum requires the 400-case v4 tactical suite")
    config, parent = _heal_parent(checkpoint, seed, suite)
    validate_seed(seed + config.n_envs - 1)
    return checkpoint, suite, config, parent, device


def _environment(
    suite: TacticalSuite, tactic: str, config: AgentConfig, seed: int
) -> DummyVecEnv:
    mixture = mixture_for(tactic)
    vec = DummyVecEnv(
        [
            lambda: TacticalEnv(
                suite, split="train", tactic_weights=mixture, config=config
            )
            for _ in range(config.n_envs)
        ]
    )
    vec.seed(seed)
    return vec


def preflight(
    *,
    seed: int,
    checkpoint: str | Path,
    suite_path: str | Path,
    device: str = "cpu",
) -> dict:
    """Verify the selected heal source and the next stage without writing files."""
    checkpoint, suite, config, parent, device = _sources(
        seed=seed, checkpoint=checkpoint, suite_path=suite_path, device=device
    )
    vec = _environment(suite, STAGES[0], config, seed)
    try:
        with cpu_threads(config.torch_threads):
            observations = vec.reset()
            model = MaskablePPO.load(checkpoint, env=vec, device=device, seed=seed)
            if training_state_identity(model) != parent["training_state"]:
                raise ValueError("curriculum attachment changed policy or optimizer")
            if not model.observation_space.contains(
                {name: value[0] for name, value in observations.items()}
            ):
                raise ValueError("curriculum observation exceeds parent policy space")
            return {
                "seed": seed,
                "heal_checkpoint": str(checkpoint),
                "heal_step": model.num_timesteps,
                "suite_digest": suite.digest,
                "first_mixture": mixture_for(STAGES[0]),
                "optimizer_loaded_intact": True,
                "device": device,
            }
    finally:
        vec.close()


def _stage(
    *,
    seed: int,
    source: Path,
    directory: Path,
    suite: TacticalSuite,
    tactic: str,
    config: AgentConfig,
    device: str,
    max_steps: int,
    eval_every: int,
    resume: bool,
    expected_source_state: dict | None,
) -> dict:
    vec = _environment(suite, tactic, config, seed)
    started = perf_counter()
    try:
        with cpu_threads(config.torch_threads):
            checkpoint = source
            if resume:
                manifest = json.loads((directory / "manifest.json").read_text())
                if (
                    manifest.get("status") != "running"
                    or manifest.get("stage") != STAGE
                    or manifest.get("seed") != seed
                    or manifest.get("tactic") != tactic
                    or manifest.get("suite_digest") != suite.digest
                    or manifest.get("mixture") != mixture_for(tactic)
                    or manifest.get("source_checkpoint_sha256") != _sha(source)
                    or manifest.get("requested_steps") != max_steps
                    or manifest.get("eval_every") != eval_every
                    or manifest.get("config") != config.to_dict()
                    or manifest.get("device") != device
                    or manifest.get("reward_parameters") != reward_parameters(config)
                    or manifest.get("contract_versions") != entity_contract_versions()
                ):
                    raise ValueError(
                        "curriculum stage cannot resume with changed settings"
                    )
                checkpoint = directory / "checkpoints" / "latest.zip"
                if _sha(checkpoint) != manifest.get("latest_checkpoint_sha256"):
                    raise ValueError(
                        "curriculum latest checkpoint differs from receipt"
                    )
            else:
                directory.mkdir(parents=True, exist_ok=False)
                (directory / "checkpoints").mkdir()
                (directory / "validation").mkdir()
                manifest = {
                    "version": RUN_VERSION,
                    "stage": STAGE,
                    "status": "running",
                    "seed": seed,
                    "tactic": tactic,
                    "suite_digest": suite.digest,
                    "mixture": mixture_for(tactic),
                    "source_checkpoint": str(source),
                    "source_checkpoint_sha256": _sha(source),
                    "requested_steps": max_steps,
                    "eval_every": eval_every,
                    "config": config.to_dict(),
                    "reward_parameters": reward_parameters(config),
                    "contract_versions": entity_contract_versions(),
                    "device": device,
                }
            vec.reset()
            model = MaskablePPO.load(checkpoint, env=vec, device=device, seed=seed)
            if expected_source_state is not None and not resume:
                if training_state_identity(model) != expected_source_state:
                    raise ValueError(
                        "curriculum attachment changed policy or optimizer"
                    )
            if resume and model.num_timesteps != manifest.get("latest_checkpoint_step"):
                raise ValueError("curriculum latest checkpoint step differs")
            model.set_logger(configure(str(directory / "logs"), ["csv", "tensorboard"]))
            if not resume:
                manifest["start_timesteps"] = model.num_timesteps
                model.save(directory / "checkpoints" / "initial.zip")
                _write(directory / "manifest.json", manifest)
            monitor = _Monitor(directory, suite, tactic, config, manifest, eval_every)
            monitor.init_callback(model)
            if not resume:
                monitor.evaluate(initial=True)
            trained = model.num_timesteps - manifest["start_timesteps"]
            monitor.next_eval = (
                manifest["start_timesteps"] + (trained // eval_every + 1) * eval_every
            )
            remaining = ((max_steps - trained) // ROLLOUT_SIZE) * ROLLOUT_SIZE
            if remaining > 0 and monitor.perfect_streak < 2:
                model.learn(
                    total_timesteps=remaining,
                    reset_num_timesteps=False,
                    callback=monitor,
                )
            if monitor.history[-1]["step"] != model.num_timesteps:
                monitor.evaluate()
            counts = monitor.history[-1]["counts"]
            if monitor.perfect_streak >= 2:
                status, reason = "passed", "two_consecutive_perfect"
            elif _passes(counts, 19):
                status, reason = "passed", "final_at_least_19_of_20"
            else:
                status, reason = "needs_review", "final_below_19_of_20"
            manifest.update(
                status=status,
                completion_reason=reason,
                end_timesteps=model.num_timesteps,
                trained_steps=model.num_timesteps - manifest["start_timesteps"],
                elapsed_seconds=manifest.get("elapsed_seconds", 0)
                + perf_counter()
                - started,
                final_counts=counts,
                history=monitor.history,
            )
            _write(directory / "manifest.json", manifest)
            return _stage_summary(directory, manifest)
    finally:
        vec.close()


def train(
    *,
    seed: int,
    checkpoint: str | Path,
    output: str | Path,
    suite_path: str | Path,
    max_steps: int = DEFAULT_MAX_STEPS,
    eval_every: int = DEFAULT_EVAL_EVERY,
    device: str = "cpu",
    resume: bool = False,
) -> dict:
    if type(max_steps) is not int or max_steps <= 0 or max_steps % ROLLOUT_SIZE:
        raise ValueError("max-steps must be a positive PPO rollout multiple")
    if type(eval_every) is not int or eval_every <= 0 or eval_every % ROLLOUT_SIZE:
        raise ValueError("eval-every must be a positive PPO rollout multiple")
    output = Path(output).resolve()
    if resume != output.exists():
        raise ValueError(
            "new runs need a fresh output; resume needs an existing output"
        )
    checkpoint, suite, config, parent, device = _sources(
        seed=seed, checkpoint=checkpoint, suite_path=suite_path, device=device
    )
    if resume:
        root = json.loads((output / "manifest.json").read_text())
        if (
            root.get("status") != "running"
            or root.get("seed") != seed
            or root.get("heal_checkpoint_sha256") != parent["checkpoint_sha256"]
            or root.get("suite_digest") != suite.digest
            or root.get("max_steps_per_stage") != max_steps
            or root.get("eval_every") != eval_every
            or root.get("device") != device
            or root.get("config") != config.to_dict()
        ):
            raise ValueError("curriculum cannot resume with changed settings")
    else:
        output.mkdir(parents=True, exist_ok=False)
        root = {
            "version": RUN_VERSION,
            "stage": STAGE,
            "status": "running",
            "seed": seed,
            "heal_checkpoint": str(checkpoint),
            "heal_checkpoint_sha256": parent["checkpoint_sha256"],
            "suite_path": str(Path(suite_path).resolve()),
            "suite_digest": suite.digest,
            "max_steps_per_stage": max_steps,
            "eval_every": eval_every,
            "device": device,
            "config": config.to_dict(),
            "reward_parameters": reward_parameters(config),
            "contract_versions": entity_contract_versions(),
            "stages": [],
        }
        _write(output / "manifest.json", root)
    source = checkpoint
    expected_state = parent["training_state"]
    for index, tactic in enumerate(STAGES):
        directory = output / f"stage-{index + 1}-{tactic}"
        previous = next(
            (row for row in root["stages"] if row["tactic"] == tactic), None
        )
        if previous is not None:
            if previous["status"] != "passed":
                raise ValueError("curriculum has a nonpassing completed stage")
            source = Path(previous["checkpoint"])
            if _sha(source) != previous["checkpoint_sha256"]:
                raise ValueError("curriculum passed checkpoint differs from receipt")
            expected_state = None
            continue
        if resume and directory.exists():
            stage_manifest = json.loads((directory / "manifest.json").read_text())
            if stage_manifest.get("status") in ("passed", "needs_review"):
                summary = _stage_summary(directory, stage_manifest)
                root["stages"].append(summary)
                if summary["status"] != "passed":
                    root["status"] = "needs_review"
                    root["review_tactic"] = tactic
                    _write(output / "manifest.json", root)
                    return root
                _write(output / "manifest.json", root)
                source = Path(summary["checkpoint"])
                expected_state = None
                continue
        summary = _stage(
            seed=seed,
            source=source,
            directory=directory,
            suite=suite,
            tactic=tactic,
            config=config,
            device=device,
            max_steps=max_steps,
            eval_every=eval_every,
            resume=resume and directory.exists(),
            expected_source_state=expected_state,
        )
        root["stages"].append(summary)
        if summary["status"] != "passed":
            root["status"] = "needs_review"
            root["review_tactic"] = tactic
            _write(output / "manifest.json", root)
            return root
        _write(output / "manifest.json", root)
        source = Path(summary["checkpoint"])
        expected_state = None
    root["status"] = "complete"
    _write(output / "manifest.json", root)
    return root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--eval-every", type=int, default=DEFAULT_EVAL_EVERY)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="cpu")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.preflight:
        print(
            json.dumps(
                preflight(
                    seed=args.seed,
                    checkpoint=args.checkpoint,
                    suite_path=args.suite,
                    device=args.device,
                ),
                indent=2,
            )
        )
        return 0
    if args.output is None:
        parser.error("training requires --output")
    result = train(
        seed=args.seed,
        checkpoint=args.checkpoint,
        output=args.output,
        suite_path=args.suite,
        max_steps=args.max_steps,
        eval_every=args.eval_every,
        device=args.device,
        resume=args.resume,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "status": result["status"],
                "stages": result["stages"],
            },
            indent=2,
        )
    )
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
