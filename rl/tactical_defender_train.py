"""Train concentrate-defender with a 67/33 healing/aggressive opponent mix.

Seed 0 can start PPO directly; seed 1 can first clone verified demonstrations.
Earlier tactics remain 10% each during imitation and PPO. No run starts on import.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from time import perf_counter

from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from engine.scripted_defender import DefenderPolicy
from rl.baselines import ModelPolicy, cpu_threads
from rl.config import AgentConfig, validate_seed
from rl.device import DEVICE_CHOICES, check_finite_training_state, resolve_device
from rl.entity_env import entity_contract_versions
from rl.model import ENTITY_ATTENTION_SCORER
from rl.rewards import reward_parameters
from rl.tactical_curriculum_train import ROLLOUT_SIZE, mixture_for
from rl.tactical_evaluate import evaluate_tactical
from rl.tactical_imitation import (
    TACTIC_WEIGHTS,
    demonstration_rows,
    supervised_warmup,
)
from rl.tactical_scenarios import BALANCED_SUITE_VERSION, TacticalEnv, TacticalSuite
from rl.tactical_witnesses import load_witnesses

RUN_VERSION = 1
STAGE = "tactical-defender-mix"
HEALING_PROBABILITY = 0.67
DEFAULT_STEPS = 245_760
DEFAULT_EVAL_EVERY = 12_288
DEFAULT_WARMUP_UPDATES = 256
DEFAULT_WARMUP_LR = 3e-5
DEFENDER_POLICIES = (DefenderPolicy.AGGRESSIVE, DefenderPolicy.HEAL_UNTIL_FULL)
PRIOR_TACTICS = ("heal", "finish", "concentrate_city")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _source(checkpoint: Path, suite: TacticalSuite, seed: int) -> AgentConfig:
    manifest = json.loads((checkpoint.parent.parent / "manifest.json").read_text())
    stage = manifest.get("stage")
    valid_stage2 = (
        stage == "tactical-curriculum"
        and checkpoint.name == "latest.zip"
        and manifest.get("tactic") == "concentrate_city"
        and manifest.get("status") == "passed"
        and manifest.get("latest_checkpoint_sha256") == _sha(checkpoint)
    )
    valid_warmup = (
        stage in ("tactical-decision-warmup", "tactical-postkill-warmup")
        and checkpoint.name == "selected.zip"
        and manifest.get("status") == "ready_for_ppo_probe"
        and manifest.get("selected_checkpoint_sha256") == _sha(checkpoint)
    )
    if (
        manifest.get("seed") != seed
        or manifest.get("suite_digest") != suite.digest
        or not (valid_stage2 or valid_warmup)
    ):
        raise ValueError(
            "source must be this seed's passed stage-2 or gated warm-up checkpoint"
        )
    config = AgentConfig.from_dict(manifest["config"])
    if (
        manifest.get("reward_parameters") != reward_parameters(config)
        or manifest.get("contract_versions") != entity_contract_versions()
    ):
        raise ValueError("stage-2 source contract differs")
    return config


def _environment(suite: TacticalSuite, config: AgentConfig, seed: int) -> DummyVecEnv:
    vec = DummyVecEnv(
        [
            lambda: TacticalEnv(
                suite,
                split="train",
                tactic_weights=mixture_for("concentrate_defender"),
                healing_defender_probability=HEALING_PROBABILITY,
                config=config,
            )
            for _ in range(config.n_envs)
        ]
    )
    vec.seed(seed)
    return vec


def _reports(model, suite: TacticalSuite, config: AgentConfig, identity: str) -> dict:
    policy = ModelPolicy(
        model,
        label="tactical-defender-mix",
        config=config,
        model_family=ENTITY_ATTENTION_SCORER,
        checkpoint_identity=identity,
    )
    reports = {
        name: evaluate_tactical(policy, suite, tactic=name) for name in PRIOR_TACTICS
    }
    reports.update(
        {
            f"concentrate_defender:{defender.value}": evaluate_tactical(
                policy,
                suite,
                tactic="concentrate_defender",
                defender_policy_override=defender,
            )
            for defender in DEFENDER_POLICIES
        }
    )
    return reports


def _counts(reports: dict) -> dict:
    return {
        name: {
            mode: report["summary"][name.split(":")[0]][mode]["captures"]
            for mode in ("deterministic", "stochastic")
        }
        for name, report in reports.items()
    }


def _score(counts: dict) -> tuple[int, int]:
    values = [value for row in counts.values() for value in row.values()]
    return min(values), sum(values)


class _Monitor(BaseCallback):
    def __init__(
        self,
        directory: Path,
        suite: TacticalSuite,
        config: AgentConfig,
        manifest: dict,
    ) -> None:
        super().__init__()
        self.directory = directory
        self.suite = suite
        self.config = config
        self.manifest = manifest
        self.history = list(manifest.get("history", []))
        self.best_score = tuple(manifest.get("best_score", (-1, -1)))
        self.perfect_streak = manifest.get("perfect_streak", 0)
        self.next_eval = (
            manifest["start_timesteps"]
            + (manifest.get("trained_steps", 0) // manifest["eval_every"] + 1)
            * manifest["eval_every"]
        )

    def _on_step(self) -> bool:
        if self.model.num_timesteps >= self.next_eval + self.model.n_envs:
            self.evaluate()
            self.next_eval += self.manifest["eval_every"]
            if self.perfect_streak >= 2:
                return False
        return True

    def evaluate(self, *, initial: bool = False) -> None:
        step = self.model.num_timesteps
        check_finite_training_state(self.model)
        latest = self.directory / "checkpoints" / "latest.zip"
        self.model.save(latest)
        identity = _sha(latest)
        reports = _reports(self.model, self.suite, self.config, identity)
        counts = _counts(reports)
        score = _score(counts)
        perfect = score[0] == 20
        self.perfect_streak = self.perfect_streak + 1 if perfect and not initial else 0
        selected = score > self.best_score
        if selected:
            shutil.copy2(latest, self.directory / "checkpoints" / "selected.zip")
            self.best_score = score
        result = {
            "version": RUN_VERSION,
            "step": step,
            "checkpoint_sha256": identity,
            "counts": counts,
            "score": list(score),
            "selected": selected,
            "perfect_streak": self.perfect_streak,
            "reports": reports,
        }
        path = self.directory / "validation" / f"step-{step:09d}.json"
        _write(path, result)
        self.history.append(
            {"step": step, "report": str(path), "counts": counts, "score": list(score)}
        )
        self.manifest.update(
            latest_checkpoint_step=step,
            latest_checkpoint_sha256=identity,
            trained_steps=step - self.manifest["start_timesteps"],
            best_score=list(self.best_score),
            perfect_streak=self.perfect_streak,
            history=self.history,
        )
        _write(self.directory / "manifest.json", self.manifest)
        print(json.dumps({"step": step, "counts": counts}), flush=True)


def preflight(
    *, seed: int, checkpoint: Path, suite_path: Path, witnesses_path: Path
) -> dict:
    validate_seed(seed)
    suite = TacticalSuite.load(suite_path)
    if suite.version != BALANCED_SUITE_VERSION:
        raise ValueError("defender mix requires the 400-case v4 suite")
    config = _source(checkpoint, suite, seed)
    witnesses = load_witnesses(witnesses_path, suite)
    vec = _environment(suite, config, seed)
    try:
        observations = vec.reset()
        model = MaskablePPO.load(checkpoint, env=vec, device="cpu", seed=seed)
        if not model.observation_space.contains(
            {name: value[0] for name, value in observations.items()}
        ):
            raise ValueError("training observation exceeds source policy space")
    finally:
        vec.close()
    return {
        "seed": seed,
        "checkpoint": str(checkpoint),
        "suite_digest": suite.digest,
        "witness_count": len(witnesses),
        "concentrate_defender_witness_count": sum(
            row["tactic"] == "concentrate_defender" for row in witnesses
        ),
        "defender_healing_probability": HEALING_PROBABILITY,
        "ppo_mixture": mixture_for("concentrate_defender"),
        "warmup_mixture": TACTIC_WEIGHTS,
    }


def train(
    *,
    seed: int,
    checkpoint: Path,
    suite_path: Path,
    witnesses_path: Path,
    output: Path,
    device: str = "cpu",
    warmup_updates: int = 0,
    warmup_batch_size: int = 64,
    warmup_learning_rate: float = DEFAULT_WARMUP_LR,
    ppo_steps: int = DEFAULT_STEPS,
    eval_every: int = DEFAULT_EVAL_EVERY,
    resume: bool = False,
) -> dict:
    if (
        type(ppo_steps) is not int
        or ppo_steps <= 0
        or ppo_steps % ROLLOUT_SIZE
        or type(eval_every) is not int
        or eval_every <= 0
        or eval_every % ROLLOUT_SIZE
    ):
        raise ValueError("PPO steps and eval interval must be rollout multiples")
    if resume != output.exists():
        raise ValueError("fresh output required unless resuming an existing run")
    device = resolve_device(device)
    source = preflight(
        seed=seed,
        checkpoint=checkpoint,
        suite_path=suite_path,
        witnesses_path=witnesses_path,
    )
    suite = TacticalSuite.load(suite_path)
    config = _source(checkpoint, suite, seed)
    vec = _environment(suite, config, seed)
    started = perf_counter()
    try:
        with cpu_threads(config.torch_threads):
            if resume:
                manifest = json.loads((output / "manifest.json").read_text())
                if (
                    manifest.get("status") != "running"
                    or manifest.get("seed") != seed
                    or manifest.get("source_checkpoint_sha256") != _sha(checkpoint)
                    or manifest.get("suite_digest") != suite.digest
                    or manifest.get("witness_digest")
                    != json.loads(witnesses_path.read_text())["digest"]
                    or manifest.get("warmup_updates") != warmup_updates
                    or manifest.get("ppo_steps") != ppo_steps
                    or manifest.get("eval_every") != eval_every
                    or manifest.get("device") != device
                ):
                    raise ValueError("cannot resume with changed run settings")
                model_path = output / "checkpoints" / "latest.zip"
                if _sha(model_path) != manifest.get("latest_checkpoint_sha256"):
                    raise ValueError("latest checkpoint differs from manifest")
            else:
                output.mkdir(parents=True)
                (output / "checkpoints").mkdir()
                (output / "validation").mkdir()
                model_path = checkpoint
                manifest = {
                    "version": RUN_VERSION,
                    "stage": STAGE,
                    "status": "running",
                    "seed": seed,
                    "source_checkpoint": str(checkpoint.resolve()),
                    "source_checkpoint_sha256": _sha(checkpoint),
                    "suite_path": str(suite_path.resolve()),
                    "suite_digest": suite.digest,
                    "witness_path": str(witnesses_path.resolve()),
                    "witness_digest": json.loads(witnesses_path.read_text())["digest"],
                    "defender_healing_probability": HEALING_PROBABILITY,
                    "ppo_mixture": source["ppo_mixture"],
                    "warmup_mixture": TACTIC_WEIGHTS,
                    "warmup_updates": warmup_updates,
                    "warmup_batch_size": warmup_batch_size,
                    "warmup_learning_rate": warmup_learning_rate,
                    "ppo_steps": ppo_steps,
                    "eval_every": eval_every,
                    "device": device,
                    "config": config.to_dict(),
                    "reward_parameters": reward_parameters(config),
                    "contract_versions": entity_contract_versions(),
                }
            vec.reset()
            model = MaskablePPO.load(model_path, env=vec, device=device, seed=seed)
            if resume:
                if model.num_timesteps != manifest["latest_checkpoint_step"]:
                    raise ValueError("checkpoint timestep differs from manifest")
            else:
                manifest["start_timesteps"] = model.num_timesteps
                if warmup_updates:
                    rows = demonstration_rows(suite, witnesses_path, config)
                    manifest["demonstration_actions"] = {
                        name: len(examples) for name, examples in rows.items()
                    }
                    manifest["warmup_history"] = supervised_warmup(
                        model,
                        rows,
                        updates=warmup_updates,
                        batch_size=warmup_batch_size,
                        learning_rate=warmup_learning_rate,
                        seed=seed,
                        max_grad_norm=config.max_grad_norm,
                    )
                    check_finite_training_state(model)
                    model.save(output / "checkpoints" / "warmup.zip")
                model.save(output / "checkpoints" / "initial.zip")
                _write(output / "manifest.json", manifest)
            model.set_logger(configure(str(output / "logs"), ["csv", "tensorboard"]))
            monitor = _Monitor(output, suite, config, manifest)
            monitor.init_callback(model)
            if not resume:
                monitor.evaluate(initial=True)
            remaining = (
                (ppo_steps - (model.num_timesteps - manifest["start_timesteps"]))
                // ROLLOUT_SIZE
                * ROLLOUT_SIZE
            )
            if remaining > 0 and monitor.perfect_streak < 2:
                model.learn(
                    total_timesteps=remaining,
                    reset_num_timesteps=False,
                    callback=monitor,
                )
            if monitor.history[-1]["step"] != model.num_timesteps:
                monitor.evaluate()
            final_counts = monitor.history[-1]["counts"]
            minimum = _score(final_counts)[0]
            manifest.update(
                status="passed"
                if monitor.perfect_streak >= 2 or minimum >= 19
                else "needs_review",
                completion_reason="two_consecutive_perfect"
                if monitor.perfect_streak >= 2
                else "final_at_least_19_of_20"
                if minimum >= 19
                else "final_below_19_of_20",
                end_timesteps=model.num_timesteps,
                elapsed_seconds=manifest.get("elapsed_seconds", 0)
                + perf_counter()
                - started,
                final_counts=final_counts,
            )
            _write(output / "manifest.json", manifest)
            return manifest
    finally:
        vec.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--witnesses", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="cpu")
    parser.add_argument("--warmup-updates", type=int, default=0)
    parser.add_argument("--warmup-batch-size", type=int, default=64)
    parser.add_argument("--warmup-learning-rate", type=float, default=DEFAULT_WARMUP_LR)
    parser.add_argument("--ppo-steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--eval-every", type=int, default=DEFAULT_EVAL_EVERY)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        print(
            json.dumps(
                preflight(
                    seed=args.seed,
                    checkpoint=args.checkpoint,
                    suite_path=args.suite,
                    witnesses_path=args.witnesses,
                ),
                indent=2,
            )
        )
        return 0
    if args.output is None:
        parser.error("--output is required for training")
    result = train(
        seed=args.seed,
        checkpoint=args.checkpoint,
        suite_path=args.suite,
        witnesses_path=args.witnesses,
        output=args.output.resolve(),
        device=args.device,
        warmup_updates=args.warmup_updates,
        warmup_batch_size=args.warmup_batch_size,
        warmup_learning_rate=args.warmup_learning_rate,
        ppo_steps=args.ppo_steps,
        eval_every=args.eval_every,
        resume=args.resume,
    )
    print(json.dumps({"status": result["status"], "counts": result["final_counts"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
