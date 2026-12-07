"""D08 warrior-defender PPO continuation on the locked D07 mixture.

This is a new run lineage from an audited EA08 selected checkpoint. It never
trains on, evaluates on, or selects checkpoints from the D07 test bank.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from time import perf_counter

from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from rl.baselines import ModelPolicy, cpu_threads
from rl.config import AgentConfig, validate_seed
from rl.defended_env import DefendedMixtureEnv
from rl.defended_evaluate import evaluate_bank, validate_bank
from rl.defended_suite import MIXTURE, DefendedSuite, verify_regression_manifest
from rl.defended_transfer import _source
from rl.device import (
    DEVICE_CHOICES,
    resolve_device,
)
from rl.device import (
    check_finite_training_state as _check_finite_training_state,
)
from rl.entity_env import entity_contract_versions
from rl.environment_spec import EA08Suite
from rl.model import ENTITY_ATTENTION_SCORER
from rl.rewards import reward_parameters
from rl.train import training_state_identity

RUN_VERSION = 1
ROLLOUT_SIZE = AgentConfig().n_envs * AgentConfig().n_steps


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def validation_score(report: dict) -> tuple[float, ...]:
    """Require open-map retention before ranking weakest defended script."""
    summary = report["summary"]
    policies = summary["defender_policy"]
    ea08 = summary["family"]["ea08"]
    canonical = summary["family"]["canonical"]
    return (
        float(
            all(
                ea08[mode]["capture_rate"] >= 0.85
                for mode in ("deterministic", "stochastic")
            )
        ),
        float(
            all(
                canonical[mode]["capture_rate"] == 1.0
                for mode in ("deterministic", "stochastic")
            )
        ),
        min(
            policies[name]["deterministic"]["capture_rate"]
            for name in ("aggressive", "defensive", "passive")
        ),
        min(
            policies[name]["stochastic"]["capture_rate"]
            for name in ("aggressive", "defensive", "passive")
        ),
        ea08["deterministic"]["capture_rate"],
        ea08["stochastic"]["capture_rate"],
        canonical["deterministic"]["capture_rate"],
        canonical["stochastic"]["capture_rate"],
        summary["family"]["defended"]["deterministic"]["capture_rate"],
        summary["family"]["defended"]["stochastic"]["capture_rate"],
    )


def warrior_gate(report: dict) -> dict:
    """Pilot review thresholds; never stop a run solely on aggregate capture."""
    summary = report["summary"]
    policies = summary["defender_policy"]
    script = {
        name: {
            mode: policies[name][mode]["capture_rate"] >= 0.75
            for mode in ("deterministic", "stochastic")
        }
        for name in ("aggressive", "defensive", "passive")
    }
    retention = {
        mode: summary["family"]["ea08"][mode]["capture_rate"] >= 0.85
        for mode in ("deterministic", "stochastic")
    }
    canonical = {
        mode: summary["family"]["canonical"][mode]["capture_rate"] == 1.0
        for mode in ("deterministic", "stochastic")
    }
    return {
        "thresholds": {"each_script": 0.75, "ea08_retention": 0.85, "canonical": 1.0},
        "script": script,
        "ea08_retention": retention,
        "canonical": canonical,
        "passes": all(all(row.values()) for row in script.values())
        and all(retention.values())
        and all(canonical.values()),
    }


class _Monitor(BaseCallback):
    def __init__(
        self,
        directory: Path,
        defended: DefendedSuite,
        ea08: EA08Suite,
        bank: dict,
        config: AgentConfig,
        eval_every: int,
        started: float,
        max_seconds: float | None,
        manifest: dict,
        inherited_score: tuple[float, ...] | None = None,
    ) -> None:
        super().__init__()
        self.directory, self.defended, self.ea08 = directory, defended, ea08
        self.bank, self.config, self.eval_every = bank, config, eval_every
        self.started, self.max_seconds = started, max_seconds
        self.manifest = manifest
        self.best_score = inherited_score
        self.history: list[dict] = []
        self.next_eval = 0
        self.stopped_for_time = False

    def _on_step(self) -> bool:
        if (
            self.max_seconds is not None
            and perf_counter() - self.started >= self.max_seconds
        ):
            self.stopped_for_time = True
            return False
        # PPO updates after on_rollout_end; the next rollout's first step is
        # the earliest callback point that can assess updated parameters.
        if self.model.num_timesteps >= self.next_eval + self.model.n_envs:
            self.evaluate()
            self.next_eval += self.eval_every
        return True

    def evaluate(self) -> None:
        step = self.model.num_timesteps
        _check_finite_training_state(self.model)
        checkpoint_path = self.directory / "checkpoints" / "latest.zip"
        self.model.save(checkpoint_path)
        checkpoint_identity = _sha(checkpoint_path)
        _write(
            self.directory / "checkpoints" / "latest.json",
            {
                "step": step,
                "sha256": checkpoint_identity,
                "validation_bank_digest": self.bank["digest"],
            },
        )
        self.manifest.update(
            latest_checkpoint_step=step,
            latest_checkpoint_sha256=checkpoint_identity,
        )
        _write(self.directory / "manifest.json", self.manifest)
        policy = ModelPolicy(
            self.model,
            label=f"d08-step-{step}",
            config=self.config,
            model_family=ENTITY_ATTENTION_SCORER,
            checkpoint_identity=checkpoint_identity,
        )
        report = evaluate_bank(policy, self.defended, self.ea08, self.bank)
        score = validation_score(report)
        selected = self.best_score is None or score > self.best_score
        report["selection_score"] = list(score)
        report["warrior_gate"] = warrior_gate(report)
        report["selected"] = selected
        path = self.directory / "validation" / f"step-{step:09d}.json"
        _write(path, report)
        self.history.append(
            {
                "step": step,
                "report": str(path),
                "score": list(score),
                "gate_passes": report["warrior_gate"]["passes"],
                "selected": selected,
            }
        )
        if selected:
            self.best_score = score
            shutil.copy2(
                self.directory / "checkpoints" / "latest.zip",
                self.directory / "checkpoints" / "selected.zip",
            )
            _write(
                self.directory / "selection.json",
                {
                    "step": step,
                    "score": list(score),
                    "report": str(path),
                    "checkpoint_sha256": _sha(
                        self.directory / "checkpoints" / "selected.zip"
                    ),
                    "warrior_gate": report["warrior_gate"],
                },
            )
        print(
            json.dumps(
                {
                    "validation_step": step,
                    "weakest_script_deterministic": score[2],
                    "weakest_script_stochastic": score[3],
                    "ea08_retained": bool(score[0]),
                    "warrior_gate": report["warrior_gate"]["passes"],
                    "selected": selected,
                }
            ),
            flush=True,
        )


def _load_parent(
    checkpoint: Path,
    seed: int,
    defended: DefendedSuite,
    ea08: EA08Suite,
    bank: dict,
) -> tuple[AgentConfig, dict, tuple[float, ...] | None]:
    if checkpoint.name == "selected.zip":
        source, manifest, selection, config = _source(checkpoint)
        if manifest["seed"] != seed:
            raise ValueError("EA08 source seed differs from requested D08 seed")
        state = training_state_identity(source)
        return (
            config,
            {
                "kind": "ea08-selected-to-d08",
                "source_checkpoint": str(checkpoint),
                "source_checkpoint_sha256": _sha(checkpoint),
                "source_manifest_sha256": _sha(
                    checkpoint.parent.parent / "manifest.json"
                ),
                "source_selection_sha256": _sha(
                    checkpoint.parent.parent / "selection.json"
                ),
                "source_selected_step": selection["step"],
                "source_training_state": state,
                "source_seed": manifest["seed"],
            },
            None,
        )
    if checkpoint.name != "latest.zip":
        raise ValueError(
            "D08 continuation requires EA08 selected.zip or D08 latest.zip"
        )
    parent = checkpoint.parent.parent
    manifest = json.loads((parent / "manifest.json").read_text())
    if (
        manifest.get("version") != RUN_VERSION
        or manifest.get("stage") != "d08-warrior"
        or manifest.get("status") not in ("running", "complete")
        or manifest.get("seed") != seed
        or manifest.get("defended_suite_digest") != defended.digest
        or manifest.get("ea08_suite_digest") != ea08.digest
        or manifest.get("validation_bank_digest") != bank["digest"]
        or manifest.get("mixture") != MIXTURE
    ):
        raise ValueError(
            "D08 latest checkpoint does not match this seed or frozen suites"
        )
    config = AgentConfig.from_dict(manifest["config"])
    source = MaskablePPO.load(checkpoint, device="cpu")
    checkpoint_sha = _sha(checkpoint)
    if source.num_timesteps != manifest.get(
        "latest_checkpoint_step", source.num_timesteps
    ):
        raise ValueError("D08 latest checkpoint step differs from its manifest")
    if manifest.get("status") == "complete" and source.num_timesteps != manifest.get(
        "end_timesteps"
    ):
        raise ValueError("completed D08 checkpoint step differs from its manifest")
    if manifest.get("latest_checkpoint_sha256") not in (None, checkpoint_sha):
        raise ValueError("D08 latest checkpoint hash differs from its manifest")
    if manifest.get("latest_checkpoint_sha256") is None:
        receipt_path = checkpoint.parent / "latest.json"
        receipt = (
            json.loads(receipt_path.read_text()) if receipt_path.is_file() else None
        )
        if not (
            isinstance(receipt, dict)
            and receipt.get("step") == source.num_timesteps
            and receipt.get("sha256") == checkpoint_sha
            and receipt.get("validation_bank_digest") == bank["digest"]
        ):
            report_path = (
                parent / "validation" / f"step-{source.num_timesteps:09d}.json"
            )
            report = (
                json.loads(report_path.read_text()) if report_path.is_file() else None
            )
            if not (
                isinstance(report, dict)
                and report.get("checkpoint_sha256") == checkpoint_sha
                and report.get("bank_digest") == bank["digest"]
            ):
                raise ValueError(
                    "D08 interrupted checkpoint has no matching validation receipt"
                )
    selection_path = parent / "selection.json"
    inherited = None
    if selection_path.is_file():
        inherited = tuple(json.loads(selection_path.read_text())["score"])
    return (
        config,
        {
            "kind": "d08-latest-to-d08",
            "source_checkpoint": str(checkpoint),
            "source_checkpoint_sha256": checkpoint_sha,
            "source_manifest_sha256": _sha(parent / "manifest.json"),
            "source_training_state": training_state_identity(source),
            "source_seed": seed,
        },
        inherited,
    )


def train(
    *,
    seed: int,
    checkpoint: str | Path,
    output: str | Path,
    defended_suite_path: str | Path,
    ea08_suite_path: str | Path,
    steps: int,
    eval_every: int = 35_840,
    max_seconds: float | None = None,
    device: str = "cpu",
) -> dict:
    validate_seed(seed)
    if type(steps) is not int or steps <= 0 or steps % ROLLOUT_SIZE:
        raise ValueError(f"steps must be a positive multiple of {ROLLOUT_SIZE}")
    if type(eval_every) is not int or eval_every <= 0 or eval_every % ROLLOUT_SIZE:
        raise ValueError(f"eval_every must be a positive multiple of {ROLLOUT_SIZE}")
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive")
    device = resolve_device(device)
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    defended = DefendedSuite.load(defended_suite_path)
    ea08 = EA08Suite.load(ea08_suite_path)
    regression_path = defended.path.with_name("regression.json")
    verify_regression_manifest(regression_path, defended, ea08)
    bank_path = defended.path.with_name("validation_bank.json")
    bank = json.loads(bank_path.read_text())
    validate_bank(bank, defended, ea08)
    config, lineage, inherited_score = _load_parent(
        checkpoint, seed, defended, ea08, bank
    )
    validate_seed(seed + config.n_envs - 1)
    output.mkdir(parents=True, exist_ok=False)
    (output / "checkpoints").mkdir()
    (output / "validation").mkdir()
    started = perf_counter()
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
            if training_state_identity(model) != lineage["source_training_state"]:
                raise ValueError("D08 attachment changed policy or optimizer state")
            model.set_logger(configure(str(output / "logs"), ["csv", "tensorboard"]))
            model.save(output / "checkpoints" / "initial.zip")
            manifest = {
                "version": RUN_VERSION,
                "stage": "d08-warrior",
                "status": "running",
                "seed": seed,
                "initial_environment_seeds": [seed + i for i in range(config.n_envs)],
                "start_timesteps": model.num_timesteps,
                "requested_steps": steps,
                "parent": lineage,
                "config": config.to_dict(),
                "reward_parameters": reward_parameters(config),
                "contract_versions": entity_contract_versions(),
                "defended_suite_path": str(defended.path),
                "defended_suite_digest": defended.digest,
                "ea08_suite_path": str(ea08.path),
                "ea08_suite_digest": ea08.digest,
                "validation_bank_digest": bank["digest"],
                "mixture": MIXTURE,
                "eval_every": eval_every,
                "max_seconds": max_seconds,
                "device": device,
            }
            _write(output / "manifest.json", manifest)
            monitor = _Monitor(
                output,
                defended,
                ea08,
                bank,
                config,
                eval_every,
                started,
                max_seconds,
                manifest,
                inherited_score,
            )
            monitor.next_eval = model.num_timesteps + eval_every
            if lineage["kind"] == "d08-latest-to-d08":
                parent_selected = checkpoint.with_name("selected.zip")
                if parent_selected.is_file():
                    shutil.copy2(
                        parent_selected, output / "checkpoints" / "selected.zip"
                    )
                    shutil.copy2(
                        checkpoint.parent.parent / "selection.json",
                        output / "selection.json",
                    )
            model.save(output / "checkpoints" / "latest.zip")
            initial_identity = _sha(output / "checkpoints" / "latest.zip")
            manifest.update(
                latest_checkpoint_step=model.num_timesteps,
                latest_checkpoint_sha256=initial_identity,
            )
            _write(
                output / "checkpoints" / "latest.json",
                {
                    "step": model.num_timesteps,
                    "sha256": initial_identity,
                    "validation_bank_digest": bank["digest"],
                },
            )
            _write(output / "manifest.json", manifest)
            model.learn(
                total_timesteps=steps, reset_num_timesteps=False, callback=monitor
            )
            if (
                not monitor.history
                or monitor.history[-1]["step"] != model.num_timesteps
            ):
                monitor.evaluate()
            manifest.update(
                status="complete",
                end_timesteps=model.num_timesteps,
                trained_steps=model.num_timesteps - manifest["start_timesteps"],
                elapsed_seconds=perf_counter() - started,
                stopped_for_time=monitor.stopped_for_time,
                latest_checkpoint_sha256=_sha(output / "checkpoints" / "latest.zip"),
                history=monitor.history,
            )
            _write(output / "manifest.json", manifest)
            return manifest
    finally:
        vec.close()


def preflight(
    *,
    seed: int,
    checkpoint: str | Path,
    defended_suite_path: str | Path,
    ea08_suite_path: str | Path,
    device: str = "cpu",
) -> dict:
    """Verify the exact parent and D07 environment without training or writing."""
    validate_seed(seed)
    device = resolve_device(device)
    checkpoint = Path(checkpoint).resolve()
    defended = DefendedSuite.load(defended_suite_path)
    ea08 = EA08Suite.load(ea08_suite_path)
    verify_regression_manifest(
        defended.path.with_name("regression.json"), defended, ea08
    )
    bank = json.loads(defended.path.with_name("validation_bank.json").read_text())
    validate_bank(bank, defended, ea08)
    config, lineage, _ = _load_parent(checkpoint, seed, defended, ea08, bank)
    validate_seed(seed + config.n_envs - 1)
    vec = DummyVecEnv(
        [
            lambda: DefendedMixtureEnv(defended, ea08, config=config)
            for _ in range(config.n_envs)
        ]
    )
    try:
        with cpu_threads(config.torch_threads):
            vec.seed(seed)
            observations = vec.reset()
            model = MaskablePPO.load(checkpoint, env=vec, device=device, seed=seed)
            if training_state_identity(model) != lineage["source_training_state"]:
                raise ValueError("D08 preflight changed policy or optimizer state")
            if not model.observation_space.contains(
                {name: array[0] for name, array in observations.items()}
            ):
                raise ValueError("D08 observation is outside the checkpoint space")
            return {
                "seed": seed,
                "source_step": model.num_timesteps,
                "source_checkpoint_sha256": lineage["source_checkpoint_sha256"],
                "optimizer_loaded_intact": True,
                "defended_suite_digest": defended.digest,
                "ea08_suite_digest": ea08.digest,
                "validation_bank_digest": bank["digest"],
                "environment_count": config.n_envs,
                "mixture": MIXTURE,
                "device": device,
            }
    finally:
        vec.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--defended-suite", type=Path, required=True)
    parser.add_argument("--ea08-suite", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--eval-every", type=int, default=35_840)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="cpu")
    parser.add_argument(
        "--preflight", action="store_true", help="validate without training or writing"
    )
    args = parser.parse_args(argv)
    if args.preflight:
        print(
            json.dumps(
                preflight(
                    seed=args.seed,
                    checkpoint=args.checkpoint,
                    defended_suite_path=args.defended_suite,
                    ea08_suite_path=args.ea08_suite,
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
        defended_suite_path=args.defended_suite,
        ea08_suite_path=args.ea08_suite,
        steps=args.steps,
        eval_every=args.eval_every,
        max_seconds=args.max_seconds,
        device=args.device,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "end_timesteps": result["end_timesteps"],
                "trained_steps": result["trained_steps"],
                "stopped_for_time": result["stopped_for_time"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
