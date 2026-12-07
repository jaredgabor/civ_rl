"""Checkpointed MaskablePPO training against generated scripted or frozen matches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import signal
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from statistics import fmean
from time import perf_counter

from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from rl.device import check_finite_training_state, resolve_device
from rl.match_observation import match_contract_versions
from rl.match_pool import OpponentPool, file_sha256
from rl.match_scenarios import (
    DEFAULT_BANK,
    DEFAULT_CONFIG,
    GeneratorConfig,
    load_validation_bank,
    validation_fingerprints,
)
from rl.match_training_env import GeneratedMatchEnv, validate_mixture

RUN_VERSION = 1
EPISODE_COLUMNS = (
    "step",
    "case_id",
    "family",
    "terrain_profile",
    "script_style",
    "opponent_id",
    "opponent_kind",
    "learner_owner",
    "initiative",
    "winner",
    "reason",
    "round",
    "learner_actions",
    "engine_actions",
    "reward",
    "reward_opening_opponent_phase",
    "reward_learner_potential",
    "reward_learner_terminal",
    "reward_opponent_phase",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _make_worker(
    config: GeneratorConfig,
    seed: int,
    rank: int,
    mixture: dict[str, float],
    excluded: frozenset[str],
    action_limit: int,
    opponent_pool: Path | None = None,
    attacker_probability: float = 0.5,
):
    return Monitor(
        GeneratedMatchEnv(
            config,
            run_seed=seed,
            worker_rank=rank,
            mixture=mixture,
            validation_fingerprints=excluded,
            action_limit=action_limit,
            opponent_pool=opponent_pool,
            attacker_probability=attacker_probability,
        )
    )


@dataclass(frozen=True, slots=True)
class TrainSettings:
    steps: int = 122_880
    eval_every: int = 12_288
    eval_cases: int = 24
    n_envs: int = 4
    n_steps: int = 256
    batch_size: int = 64
    n_epochs: int = 5
    learning_rate: float = 3e-5
    clip_range: float = 0.1
    target_kl: float = 0.02
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    gamma: float = 1.0
    gae_lambda: float = 0.95
    action_limit: int = 1000
    env_mode: str = "subproc"
    device: str = "cpu"
    max_seconds: float | None = None
    attacker_probability: float = 0.5

    def validate(self) -> None:
        if not 0.0 <= self.attacker_probability <= 1.0:
            raise ValueError("attacker probability must be between 0 and 1")
        rollout = self.n_envs * self.n_steps
        if (
            type(self.steps) is not int
            or type(self.eval_every) is not int
            or type(self.n_envs) is not int
            or type(self.n_steps) is not int
            or type(self.batch_size) is not int
            or type(self.n_epochs) is not int
            or type(self.eval_cases) is not int
            or type(self.action_limit) is not int
            or min(
                self.steps,
                self.eval_every,
                self.n_envs,
                self.n_steps,
                self.batch_size,
                self.n_epochs,
                self.eval_cases,
                self.action_limit,
            )
            <= 0
            or self.steps % rollout
            or self.eval_every % rollout
            or rollout % self.batch_size
            or self.eval_cases > 24
            or self.env_mode not in ("dummy", "subproc")
            or self.gamma != 1.0
            or not 0 < self.gae_lambda <= 1
            or not 0 < self.learning_rate < 1
            or not 0 < self.clip_range < 1
            or not 0 < self.target_kl < 1
            or self.ent_coef < 0
            or self.max_grad_norm <= 0
            or (self.max_seconds is not None and self.max_seconds <= 0)
        ):
            raise ValueError("invalid SP06 training settings or rollout divisibility")
        resolve_device(self.device)


class EpisodeCallback(BaseCallback):
    def __init__(self, started: float, max_seconds: float | None) -> None:
        super().__init__(verbose=0)
        self.started = started
        self.max_seconds = max_seconds
        self.timed_out = False
        self.rows: list[dict] = []
        self.engine_actions = 0

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"], strict=True):
            if not done:
                continue
            result = info["result"]
            episode = info["episode"]
            self.rows.append(
                {
                    "step": self.num_timesteps,
                    "case_id": info["case_id"],
                    "family": info["family"],
                    "terrain_profile": info["terrain_profile"],
                    "script_style": info["script_style"],
                    "opponent_id": info["opponent_id"],
                    "opponent_kind": info["opponent_kind"],
                    "learner_owner": info["learner_owner"],
                    "initiative": info["initiative"],
                    "winner": "draw" if result.winner is None else int(result.winner),
                    "reason": result.reason.value,
                    "round": result.round,
                    "learner_actions": episode["l"],
                    "engine_actions": info["engine_action_count"],
                    "reward": episode["r"],
                    **{
                        f"reward_{name}": value
                        for name, value in info["episode_reward_components"].items()
                    },
                }
            )
            self.engine_actions += info["engine_action_count"]
        if (
            self.max_seconds is not None
            and perf_counter() - self.started >= self.max_seconds
        ):
            self.timed_out = True
            return False
        return True


def _source_lineage(checkpoint: Path, seed: int) -> dict:
    if checkpoint.name == "initial.zip":
        receipt_path = checkpoint.with_name("conversion.json")
        receipt = json.loads(receipt_path.read_text())
        if (
            receipt["seed"] != seed
            or receipt["target_sha256"] != _sha(checkpoint)
            or receipt["target_contract_versions"] != match_contract_versions()
        ):
            raise ValueError("converted parent receipt differs from checkpoint")
        return {
            "kind": "converted_initial",
            "receipt_path": str(receipt_path),
            "receipt_sha256": _sha(receipt_path),
        }
    if checkpoint.name != "selected.zip" or checkpoint.parent.name != "checkpoints":
        raise ValueError("new run needs converted initial.zip or selected.zip")
    manifest_path = checkpoint.parent.parent / "manifest.json"
    parent = json.loads(manifest_path.read_text())
    selected_step = parent.get("selected_step")
    if (
        parent.get("seed") != seed
        or parent.get("stage")
        not in (
            "sp06-scripted-general-combat",
            "sp07-scripted-curriculum",
            "sp08-frozen-opponent",
        )
        or parent.get("contract_versions") != match_contract_versions()
        or parent.get("selected_sha256") != _sha(checkpoint)
        or type(selected_step) is not int
        or selected_step <= 0
        or not any(
            item.get("step") == selected_step
            and item.get("checkpoint_sha256") == parent["selected_sha256"]
            for item in parent.get("evaluations", [])
        )
    ):
        raise ValueError("selected parent checkpoint does not match its manifest")
    return {
        "kind": "selected_policy",
        "parent_manifest": str(manifest_path),
        "parent_manifest_sha256": _sha(manifest_path),
        "parent_stage": parent["stage"],
        "parent_selected_step": selected_step,
        "parent_bank_digest": parent["bank_digest"],
        "parent_mixture": parent["mixture"],
    }


def _source_spec(
    seed: int,
    checkpoint: Path,
    bank_path: Path,
    config_path: Path,
    settings: TrainSettings,
    mixture: dict[str, float],
    opponent_pool: Path | None = None,
) -> tuple[dict, GeneratorConfig, frozenset[str]]:
    settings.validate()
    config = GeneratorConfig.load(config_path)
    bank, cases = load_validation_bank(bank_path, config)
    excluded = validation_fingerprints(cases)
    if not mixture.keys() <= {case.family for case in cases}:
        raise ValueError("validation bank lacks a training family")
    payload = {
        "version": RUN_VERSION,
        "stage": (
            "sp08-frozen-opponent"
            if opponent_pool is not None
            else "sp06-scripted-general-combat"
            if checkpoint.name == "initial.zip"
            else "sp07-scripted-curriculum"
        ),
        "seed": seed,
        "source_checkpoint": str(checkpoint.resolve()),
        "source_sha256": _sha(checkpoint),
        "bank_path": str(bank_path.resolve()),
        "bank_digest": bank["digest"],
        "config_path": str(config_path.resolve()),
        "config_sha256": _sha(config_path),
        "contract_versions": match_contract_versions(),
        "mixture": mixture,
        "settings": asdict(settings),
    }
    if opponent_pool is not None:
        OpponentPool(opponent_pool)
        payload["opponent_pool"] = {
            "manifest": str(opponent_pool.resolve()),
            "sha256": file_sha256(opponent_pool),
        }
    return payload, config, excluded


def _make_vec(
    config: GeneratorConfig,
    seed: int,
    mixture: dict[str, float],
    excluded: frozenset[str],
    settings: TrainSettings,
    opponent_pool: Path | None = None,
):
    factories = [
        partial(
            _make_worker,
            config,
            seed,
            rank,
            mixture,
            excluded,
            settings.action_limit,
            opponent_pool,
            settings.attacker_probability,
        )
        for rank in range(settings.n_envs)
    ]
    if settings.env_mode == "subproc":
        return SubprocVecEnv(factories, start_method="spawn")
    return DummyVecEnv(factories)


def _load_model(
    checkpoint: Path, vec, settings: TrainSettings, seed: int, *, resume: bool
):
    overrides = (
        {}
        if resume
        else {
            "seed": seed,
            "n_steps": settings.n_steps,
            "batch_size": settings.batch_size,
            "n_epochs": settings.n_epochs,
            "learning_rate": settings.learning_rate,
            "clip_range": settings.clip_range,
            "target_kl": settings.target_kl,
            "ent_coef": settings.ent_coef,
            "max_grad_norm": settings.max_grad_norm,
            "gamma": settings.gamma,
            "gae_lambda": settings.gae_lambda,
        }
    )
    model = MaskablePPO.load(
        checkpoint, env=vec, device=settings.device, custom_objects=overrides
    )
    if model.policy.feature_schema != "match" or model.gamma != 1.0:
        raise ValueError("SP06 needs a match-schema gamma-one checkpoint")
    if (
        model.n_steps != settings.n_steps
        or model.batch_size != settings.batch_size
        or model.n_epochs != settings.n_epochs
    ):
        raise ValueError("checkpoint rollout settings differ")
    if not resume:
        model.set_random_seed(seed)
        if checkpoint.name == "selected.zip":
            # A new curriculum block has its own action budget and episode stream.
            # Keep the transferred policy and optimizer, but discard the old
            # rollout observation and reset only stage-local counters.
            model.num_timesteps = 0
            model._total_timesteps = 0
            model._num_timesteps_at_start = 0
            model._last_obs = None
            model._last_episode_starts = None
            model._episode_num = 0
    return model


def _checkpoint(model: MaskablePPO, path: Path) -> str:
    check_finite_training_state(model)
    temporary = path.with_name(path.stem + ".tmp.zip")
    model.save(temporary)
    temporary.replace(path)
    return _sha(path)


def _evaluate(
    checkpoint: Path,
    bank: Path,
    config_path: Path,
    families: tuple[str, ...],
    settings: TrainSettings,
    directory: Path,
) -> dict:
    command = [
        sys.executable,
        "-m",
        "rl.match_evaluate",
        "--checkpoint",
        str(checkpoint),
        "--bank",
        str(bank),
        "--config",
        str(config_path),
        "--cases-per-family",
        str(settings.eval_cases),
        "--action-limit",
        str(settings.action_limit),
        "--output",
        str(directory),
    ]
    for family in families:
        command.extend(("--family", family))
    started = perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode:
        raise RuntimeError(f"checkpoint evaluation failed: {completed.stderr[-4000:]}")
    report = json.loads((directory / "report.json").read_text())
    return {
        "step": int(checkpoint.stem.split("-")[-1]),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha(checkpoint),
        "report": str(directory / "report.json"),
        "episodes": report["episodes"],
        "elapsed_seconds": perf_counter() - started,
        "match_score": fmean(row["match_score"] for row in report["overall"]),
        "action_guard_hits": sum(row["action_guard_hits"] for row in report["overall"]),
    }


def train(
    *,
    seed: int,
    checkpoint: Path,
    output: Path,
    bank_path: Path = DEFAULT_BANK,
    config_path: Path = DEFAULT_CONFIG,
    mixture: dict[str, float],
    settings: TrainSettings,
    resume: bool = False,
    opponent_pool: Path | None = None,
) -> dict:
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    mixture = validate_mixture(mixture)
    checkpoint = checkpoint.resolve()
    output = output.resolve()
    bank_path = bank_path.resolve()
    config_path = config_path.resolve()
    if opponent_pool is not None:
        opponent_pool = opponent_pool.resolve()
    spec, config, excluded = _source_spec(
        seed,
        checkpoint
        if not resume
        else Path(
            json.loads((output / "manifest.json").read_text())["source_checkpoint"]
        ),
        bank_path,
        config_path,
        settings,
        mixture,
        opponent_pool,
    )
    rollout = settings.n_envs * settings.n_steps
    if resume:
        manifest = json.loads((output / "manifest.json").read_text())
        previous_settings = dict(manifest["settings"])
        previous_settings.setdefault("attacker_probability", 0.5)
        previous_settings["steps"] = settings.steps
        previous_settings["max_seconds"] = settings.max_seconds
        expected = {**spec, "settings": {**asdict(settings)}}
        if (
            checkpoint != output / "checkpoints/latest.zip"
            or manifest["latest_sha256"] != _sha(checkpoint)
            or manifest["latest_step"] % rollout
            or settings.steps < manifest["latest_step"]
            or previous_settings != asdict(settings)
            or any(manifest[key] != expected[key] for key in spec if key != "settings")
        ):
            raise ValueError(
                "resume checkpoint, bank, seed, mixture, or settings differ"
            )
        manifest["settings"] = asdict(settings)
        manifest["resume_count"] += 1
        manifest["resume_mode"] = (
            "optimizer-preserved; new episode streams (not bitwise exact)"
        )
    else:
        if output.exists():
            raise FileExistsError(output)
        source_lineage = _source_lineage(checkpoint, seed)
        output.mkdir(parents=True)
        (output / "checkpoints").mkdir()
        (output / "validation").mkdir()
        manifest = {
            **spec,
            "source_lineage": source_lineage,
            "status": "running",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "latest_step": 0,
            "latest_sha256": None,
            "resume_count": 0,
            "resume_mode": None,
            "evaluations": [],
            "selected_step": None,
            "selected_sha256": None,
            "best_match_score": None,
            "training_seconds": 0.0,
            "evaluation_seconds": 0.0,
            "completed_episodes": 0,
            "completed_engine_actions": 0,
        }
        shutil.copy2(checkpoint, output / "checkpoints/latest.zip")
        manifest["latest_sha256"] = _sha(output / "checkpoints/latest.zip")
    _write_json(output / "manifest.json", manifest)
    mode = "a" if resume else "w"
    if resume:
        with (output / "episodes.csv").open(newline="") as existing:
            episode_columns = tuple(next(csv.reader(existing)))
    else:
        episode_columns = EPISODE_COLUMNS
    old_term_handler = signal.getsignal(signal.SIGTERM)

    def interrupt_on_term(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt_on_term)
    with (output / "episodes.csv").open(mode, newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=episode_columns,
            extrasaction="ignore",
        )
        if not resume:
            writer.writeheader()
        vec = None
        try:
            vec = _make_vec(config, seed, mixture, excluded, settings, opponent_pool)
            model = _load_model(
                checkpoint,
                vec,
                settings,
                seed,
                resume=resume and manifest["latest_step"] > 0,
            )
            log_dir = (
                output
                / "logs"
                / (f"resume-{manifest['resume_count']:02d}" if resume else "initial")
            )
            model.set_logger(configure(str(log_dir), ["stdout", "csv", "tensorboard"]))
            if not resume:
                manifest["latest_sha256"] = _checkpoint(
                    model, output / "checkpoints/latest.zip"
                )
                _write_json(output / "manifest.json", manifest)
            run_started = perf_counter()
            train_started = run_started
            families = tuple(mixture)
            while model.num_timesteps < settings.steps:
                callback = EpisodeCallback(run_started, settings.max_seconds)
                before = model.num_timesteps
                model.learn(
                    total_timesteps=rollout,
                    reset_num_timesteps=False,
                    callback=callback,
                    progress_bar=False,
                )
                if callback.timed_out or model.num_timesteps - before != rollout:
                    manifest["status"] = "wall_time_cap"
                    break
                writer.writerows(callback.rows)
                handle.flush()
                manifest["completed_episodes"] += len(callback.rows)
                manifest["completed_engine_actions"] += callback.engine_actions
                step = model.num_timesteps
                manifest["latest_sha256"] = _checkpoint(
                    model, output / "checkpoints/latest.zip"
                )
                manifest["latest_step"] = step
                manifest["training_seconds"] += perf_counter() - train_started
                _write_json(output / "manifest.json", manifest)
                if step % settings.eval_every == 0:
                    saved = output / f"checkpoints/step-{step:09d}.zip"
                    shutil.copy2(output / "checkpoints/latest.zip", saved)
                    report_dir = output / f"validation/step-{step:09d}"
                    evaluation = _evaluate(
                        saved, bank_path, config_path, families, settings, report_dir
                    )
                    manifest["evaluations"].append(evaluation)
                    manifest["evaluation_seconds"] += evaluation["elapsed_seconds"]
                    if (
                        manifest["best_match_score"] is None
                        or evaluation["match_score"] > manifest["best_match_score"]
                    ):
                        manifest["best_match_score"] = evaluation["match_score"]
                        manifest["selected_step"] = step
                        selected = output / "checkpoints/selected.zip"
                        shutil.copy2(saved, selected)
                        manifest["selected_sha256"] = _sha(selected)
                    _write_json(output / "manifest.json", manifest)
                train_started = perf_counter()
                if step >= settings.steps:
                    manifest["status"] = "complete"
                    break
                if (
                    settings.max_seconds is not None
                    and perf_counter() - run_started >= settings.max_seconds
                ):
                    manifest["status"] = "wall_time_cap"
                    break
            else:
                manifest["status"] = "complete"
        except KeyboardInterrupt:
            manifest["status"] = "interrupted"
        except Exception:
            manifest["status"] = "error"
            _write_json(output / "manifest.json", manifest)
            raise
        finally:
            if vec is not None:
                vec.close()
            signal.signal(signal.SIGTERM, old_term_handler)
    manifest["learner_actions_per_training_second"] = (
        manifest["latest_step"] / manifest["training_seconds"]
        if manifest["training_seconds"]
        else None
    )
    manifest["engine_actions_per_training_second"] = (
        manifest["completed_engine_actions"] / manifest["training_seconds"]
        if manifest["training_seconds"]
        else None
    )
    _write_json(output / "manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--opponent-pool", type=Path)
    parser.add_argument(
        "--mix",
        action="append",
        default=[],
        help="family=probability; repeat; defaults to 3v3 only",
    )
    parser.add_argument("--steps", type=int, default=122_880)
    parser.add_argument("--eval-every", type=int, default=12_288)
    parser.add_argument("--eval-cases", type=int, default=24)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--n-steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--env-mode", choices=("dummy", "subproc"), default="subproc")
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--action-limit", type=int, default=1000)
    parser.add_argument("--attacker-probability", type=float, default=0.5)
    args = parser.parse_args()
    if args.status:
        print((args.output / "manifest.json").read_text())
        return 0
    if args.seed is None or args.checkpoint is None:
        parser.error("--seed and --checkpoint are required to train")
    mixture: dict[str, float] = {}
    try:
        for value in args.mix or ["elimination_3v3=1.0"]:
            family, weight = value.split("=", 1)
            if family in mixture:
                raise ValueError("duplicate family in mixture")
            mixture[family] = float(weight)
        settings = TrainSettings(
            steps=args.steps,
            eval_every=args.eval_every,
            eval_cases=args.eval_cases,
            n_envs=args.n_envs,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            learning_rate=args.learning_rate,
            device=args.device,
            env_mode=args.env_mode,
            max_seconds=args.max_seconds,
            action_limit=args.action_limit,
            attacker_probability=args.attacker_probability,
        )
        result = train(
            seed=args.seed,
            checkpoint=args.checkpoint,
            output=args.output,
            bank_path=args.bank,
            config_path=args.config,
            mixture=mixture,
            settings=settings,
            resume=args.resume,
            opponent_pool=args.opponent_pool,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"SP06 training error: {exc}\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "latest_step",
                    "selected_step",
                    "best_match_score",
                    "training_seconds",
                    "evaluation_seconds",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
