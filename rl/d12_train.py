"""D12 attacker-policy continuation on D08 episodes plus tactical drills."""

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
from rl.d12_env import D12_MIXTURE, EXPANDED_TACTICAL_MIXTURE, D12MixtureEnv
from rl.defended_evaluate import evaluate_bank, validate_bank
from rl.defended_suite import MIXTURE, DefendedSuite, verify_regression_manifest
from rl.defended_train import warrior_gate
from rl.device import DEVICE_CHOICES, check_finite_training_state, resolve_device
from rl.entity_env import entity_contract_versions
from rl.environment_spec import EA08Suite
from rl.model import ENTITY_ATTENTION_SCORER
from rl.rewards import reward_parameters
from rl.tactical_evaluate import evaluate_tactical
from rl.tactical_scenarios import TacticalSuite
from rl.train import training_state_identity

RUN_VERSION = 1
REWARD_PRESET = "turn-tactics-v1"
ROLLOUT_SIZE = AgentConfig().n_envs * AgentConfig().n_steps
ACCEPTED_TACTICAL_DIGEST = (
    "49c877fe22892ba6e6e3ee2f48b19c4e03b79137d97e57cc0be2ee493a6102dc"
)
ACCEPTED_EXPANDED_TACTICAL_DIGEST = (
    "39bb7e7e5a88f24a7b384bf8175225b3d080cd769eb3438a2f958490b2e6df52"
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _tactical_counts(report: dict) -> dict[str, int]:
    return {
        mode: sum(row[mode]["captures"] for row in report["summary"].values())
        for mode in ("deterministic", "stochastic")
    }


def _training_spec(tactical: TacticalSuite) -> tuple[str, dict[str, float]]:
    if tactical.version == 2 and tactical.digest == ACCEPTED_TACTICAL_DIGEST:
        return "d12-tactical", D12_MIXTURE
    if tactical.version == 3 and tactical.digest == ACCEPTED_EXPANDED_TACTICAL_DIGEST:
        return "d12-tactical-expanded", EXPANDED_TACTICAL_MIXTURE
    raise ValueError("tactical suite is not one of the accepted frozen versions")


def _selection(full: dict, tactical: dict, baseline: dict) -> tuple[bool, list]:
    gate = warrior_gate(full)["passes"]
    counts = _tactical_counts(tactical)
    improved = sum(counts.values()) > sum(baseline.values())
    policies = full["summary"]["defender_policy"]
    family = full["summary"]["family"]
    score = [
        counts["deterministic"] + counts["stochastic"],
        counts["deterministic"],
        counts["stochastic"],
        min(
            policies[name]["deterministic"]["capture_rate"]
            for name in ("aggressive", "defensive", "passive")
        ),
        min(
            policies[name]["stochastic"]["capture_rate"]
            for name in ("aggressive", "defensive", "passive")
        ),
        family["defended"]["deterministic"]["capture_rate"],
        family["defended"]["stochastic"]["capture_rate"],
        family["ea08"]["deterministic"]["capture_rate"],
        family["ea08"]["stochastic"]["capture_rate"],
    ]
    return gate and improved, score


def _sources(
    defended_path: str | Path, ea08_path: str | Path, tactical_path: str | Path
):
    defended = DefendedSuite.load(defended_path)
    ea08 = EA08Suite.load(ea08_path)
    tactical = TacticalSuite.load(tactical_path)
    _training_spec(tactical)
    verify_regression_manifest(
        defended.path.with_name("regression.json"), defended, ea08
    )
    bank = json.loads(defended.path.with_name("validation_bank.json").read_text())
    validate_bank(bank, defended, ea08)
    if bank["split"] != "validation":
        raise ValueError("D12 selection must use the validation bank")
    return defended, ea08, tactical, bank


def _parent(
    checkpoint: Path,
    seed: int,
    defended: DefendedSuite,
    ea08: EA08Suite,
    tactical: TacticalSuite,
    bank: dict,
) -> tuple[AgentConfig, dict, dict | None, Path | None, dict | None]:
    stage, mixture = _training_spec(tactical)
    directory = checkpoint.parent.parent
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("seed") != seed:
        raise ValueError("D12 parent checkpoint must belong to the same seed")
    checkpoint_sha = _sha(checkpoint)
    if (
        tactical.version == 2
        and checkpoint.name == "selected.zip"
        and manifest.get("stage") == "d08-warrior"
    ):
        selection = json.loads((directory / "selection.json").read_text())
        if selection.get("checkpoint_sha256") != checkpoint_sha:
            raise ValueError("D08 selected checkpoint differs from its receipt")
        if (
            manifest.get("status") not in ("running", "complete")
            or manifest.get("contract_versions") != entity_contract_versions()
            or manifest.get("config", {}).get("reward_preset") != "turn-damage-v2"
            or manifest.get("seed") != seed
            or manifest.get("version") != 1
            or selection.get("step") is None
            or manifest.get("defended_suite_digest") != defended.digest
            or manifest.get("ea08_suite_digest") != ea08.digest
            or manifest.get("validation_bank_digest") != bank["digest"]
            or manifest.get("mixture") != MIXTURE
        ):
            raise ValueError("D08 parent differs from frozen D12 source suites")
        source = MaskablePPO.load(checkpoint, device="cpu")
        if source.num_timesteps != selection["step"]:
            raise ValueError("D08 selected checkpoint step differs from its receipt")
        config = replace(
            AgentConfig.from_dict(manifest["config"]), reward_preset=REWARD_PRESET
        )
        lineage = {
            "kind": "d08-selected-to-d12",
            "source_checkpoint": str(checkpoint),
            "source_checkpoint_sha256": checkpoint_sha,
            "source_manifest_sha256": _sha(directory / "manifest.json"),
            "source_selection_sha256": _sha(directory / "selection.json"),
            "source_training_state": training_state_identity(source),
            "source_seed": seed,
        }
        return config, lineage, None, None, None
    if (
        tactical.version == 3
        and checkpoint.name == "selected.zip"
        and manifest.get("stage") == "d12-tactical"
    ):
        selection_path = directory / "selection.json"
        selection = json.loads(selection_path.read_text())
        config = AgentConfig.from_dict(manifest["config"])
        if (
            manifest.get("version") != RUN_VERSION
            or manifest.get("status") != "complete"
            or manifest.get("contract_versions") != entity_contract_versions()
            or config.reward_preset != REWARD_PRESET
            or manifest.get("reward_parameters") != reward_parameters(config)
            or manifest.get("defended_suite_digest") != defended.digest
            or manifest.get("ea08_suite_digest") != ea08.digest
            or manifest.get("tactical_suite_digest") != ACCEPTED_TACTICAL_DIGEST
            or manifest.get("validation_bank_digest") != bank["digest"]
            or manifest.get("mixture") != D12_MIXTURE
            or manifest.get("d08_conditional_mixture") != MIXTURE
            or selection.get("checkpoint_sha256") != checkpoint_sha
        ):
            raise ValueError("D12 selected parent differs from frozen expanded source")
        source = MaskablePPO.load(checkpoint, device="cpu")
        if source.num_timesteps != selection.get("step"):
            raise ValueError("D12 selected checkpoint step differs from its receipt")
        lineage = {
            "kind": "d12-selected-to-expanded",
            "source_checkpoint": str(checkpoint),
            "source_checkpoint_sha256": checkpoint_sha,
            "source_manifest_sha256": _sha(directory / "manifest.json"),
            "source_selection_sha256": _sha(selection_path),
            "source_training_state": training_state_identity(source),
            "source_seed": seed,
            "root_d08_parent": manifest["root_d08_parent"],
        }
        return config, lineage, None, None, None
    if checkpoint.name != "latest.zip" or manifest.get("stage") != stage:
        raise ValueError(
            "tactical continuation needs the selected source or same-stage latest.zip"
        )
    config = AgentConfig.from_dict(manifest["config"])
    if (
        manifest.get("version") != RUN_VERSION
        or manifest.get("status") not in ("running", "complete")
        or config.reward_preset != REWARD_PRESET
        or manifest.get("reward_parameters") != reward_parameters(config)
        or manifest.get("defended_suite_digest") != defended.digest
        or manifest.get("ea08_suite_digest") != ea08.digest
        or manifest.get("tactical_suite_digest") != tactical.digest
        or manifest.get("validation_bank_digest") != bank["digest"]
        or manifest.get("mixture") != mixture
        or manifest.get("d08_conditional_mixture") != MIXTURE
        or manifest.get("latest_checkpoint_sha256") != checkpoint_sha
    ):
        raise ValueError("D12 latest checkpoint differs from its frozen run")
    source = MaskablePPO.load(checkpoint, device="cpu")
    if source.num_timesteps != manifest.get("latest_checkpoint_step"):
        raise ValueError("D12 latest checkpoint step differs from manifest")
    selection_path = directory / "selection.json"
    selection = json.loads(selection_path.read_text())
    selected_path = directory / "checkpoints" / "selected.zip"
    if selection.get("checkpoint_sha256") != _sha(selected_path):
        raise ValueError("D12 selected checkpoint differs from its receipt")
    baseline = manifest.get("baseline_tactical")
    if not isinstance(baseline, dict) or set(baseline) != {
        "deterministic",
        "stochastic",
    }:
        raise ValueError("D12 resume lacks original tactical baseline")
    lineage = {
        "kind": "d12-latest-to-d12",
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": checkpoint_sha,
        "source_manifest_sha256": _sha(directory / "manifest.json"),
        "source_training_state": training_state_identity(source),
        "source_seed": seed,
        "root_d08_parent": manifest["root_d08_parent"],
    }
    return config, lineage, baseline, selected_path, selection


class _Monitor(BaseCallback):
    def __init__(
        self,
        directory: Path,
        defended: DefendedSuite,
        ea08: EA08Suite,
        tactical: TacticalSuite,
        bank: dict,
        config: AgentConfig,
        manifest: dict,
        eval_every: int,
        started: float,
        max_seconds: float | None,
        baseline: dict | None,
        inherited_selected: Path | None,
        inherited_selection: dict | None,
    ) -> None:
        super().__init__()
        self.directory = directory
        self.defended, self.ea08, self.tactical = defended, ea08, tactical
        self.bank, self.config, self.manifest = bank, config, manifest
        self.eval_every, self.started, self.max_seconds = (
            eval_every,
            started,
            max_seconds,
        )
        self.baseline = baseline
        self.inherited_selected = inherited_selected
        self.inherited_selection = inherited_selection
        self.best_score = (
            None
            if inherited_selection is None or not inherited_selection.get("eligible")
            else tuple(inherited_selection["score"])
        )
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
            label=f"d12-step-{step}",
            config=self.config,
            model_family=ENTITY_ATTENTION_SCORER,
            checkpoint_identity=identity,
        )
        full = evaluate_bank(policy, self.defended, self.ea08, self.bank)
        tactical = evaluate_tactical(policy, self.tactical)
        if self.baseline is None:
            self.baseline = _tactical_counts(tactical)
            self.manifest["baseline_tactical"] = self.baseline
        eligible, score = _selection(full, tactical, self.baseline)
        selected = (
            not initial
            and eligible
            and (self.best_score is None or tuple(score) > self.best_score)
        )
        report = {
            "version": RUN_VERSION,
            "step": step,
            "checkpoint_sha256": identity,
            "d08_validation": full,
            "tactical_validation": tactical,
            "warrior_gate": warrior_gate(full),
            "baseline_tactical": self.baseline,
            "tactical_counts": _tactical_counts(tactical),
            "eligible": eligible,
            "selection_score": score,
            "selected": selected,
        }
        path = self.directory / "validation" / f"step-{step:09d}.json"
        _write(path, report)
        if initial:
            if self.inherited_selected is None:
                shutil.copy2(latest, self.directory / "checkpoints" / "selected.zip")
                _write(
                    self.directory / "selection.json",
                    {
                        "step": step,
                        "score": None,
                        "eligible": False,
                        "report": str(path),
                        "checkpoint_sha256": identity,
                        "reason": (
                            "unchanged D12 parent baseline"
                            if self.tactical.version == 3
                            else "unchanged D08 parent baseline"
                        ),
                    },
                )
            else:
                shutil.copy2(
                    self.inherited_selected,
                    self.directory / "checkpoints" / "selected.zip",
                )
                _write(self.directory / "selection.json", self.inherited_selection)
        elif selected:
            self.best_score = tuple(score)
            shutil.copy2(latest, self.directory / "checkpoints" / "selected.zip")
            _write(
                self.directory / "selection.json",
                {
                    "step": step,
                    "score": score,
                    "eligible": True,
                    "report": str(path),
                    "checkpoint_sha256": identity,
                    "warrior_gate": report["warrior_gate"],
                    "tactical_counts": report["tactical_counts"],
                },
            )
        self.history.append(
            {
                "step": step,
                "report": str(path),
                "eligible": eligible,
                "selected": selected,
            }
        )
        _write(self.directory / "manifest.json", self.manifest)
        print(
            json.dumps(
                {
                    "validation_step": step,
                    "warrior_gate": report["warrior_gate"]["passes"],
                    "tactical_counts": report["tactical_counts"],
                    "selected": selected,
                }
            ),
            flush=True,
        )


def train(
    *,
    seed: int,
    checkpoint: str | Path,
    output: str | Path,
    defended_suite_path: str | Path,
    ea08_suite_path: str | Path,
    tactical_suite_path: str | Path,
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
    defended, ea08, tactical, bank = _sources(
        defended_suite_path, ea08_suite_path, tactical_suite_path
    )
    config, lineage, baseline, inherited_selected, inherited_selection = _parent(
        checkpoint, seed, defended, ea08, tactical, bank
    )
    stage, mixture = _training_spec(tactical)
    validate_seed(seed + config.n_envs - 1)
    vec = DummyVecEnv(
        [
            lambda: D12MixtureEnv(
                defended,
                ea08,
                tactical,
                config=config,
                tactical_probability=mixture["tactical"],
            )
            for _ in range(config.n_envs)
        ]
    )
    started = perf_counter()
    try:
        with cpu_threads(config.torch_threads):
            vec.seed(seed)
            observations = vec.reset()
            model = MaskablePPO.load(checkpoint, env=vec, device=device, seed=seed)
            if training_state_identity(model) != lineage["source_training_state"]:
                raise ValueError("D12 attachment changed policy or optimizer state")
            if not model.observation_space.contains(
                {name: value[0] for name, value in observations.items()}
            ):
                raise ValueError("D12 observation exceeds the parent policy space")
            output.mkdir(parents=True, exist_ok=False)
            (output / "checkpoints").mkdir()
            (output / "validation").mkdir()
            model.set_logger(configure(str(output / "logs"), ["csv", "tensorboard"]))
            model.save(output / "checkpoints" / "initial.zip")
            manifest = {
                "version": RUN_VERSION,
                "stage": stage,
                "status": "running",
                "seed": seed,
                "start_timesteps": model.num_timesteps,
                "requested_steps": steps,
                "initial_environment_seeds": [seed + i for i in range(config.n_envs)],
                "parent": lineage,
                "root_d08_parent": lineage.get(
                    "root_d08_parent", lineage["source_checkpoint_sha256"]
                ),
                "config": config.to_dict(),
                "reward_parameters": reward_parameters(config),
                "contract_versions": entity_contract_versions(),
                "defended_suite_path": str(defended.path),
                "defended_suite_digest": defended.digest,
                "ea08_suite_path": str(ea08.path),
                "ea08_suite_digest": ea08.digest,
                "tactical_suite_path": str(Path(tactical_suite_path).resolve()),
                "tactical_suite_digest": tactical.digest,
                "validation_bank_digest": bank["digest"],
                "mixture": mixture,
                "d08_conditional_mixture": MIXTURE,
                "eval_every": eval_every,
                "max_seconds": max_seconds,
                "device": device,
            }
            if baseline is not None:
                manifest["baseline_tactical"] = baseline
            _write(output / "manifest.json", manifest)
            monitor = _Monitor(
                output,
                defended,
                ea08,
                tactical,
                bank,
                config,
                manifest,
                eval_every,
                started,
                max_seconds,
                baseline,
                inherited_selected,
                inherited_selection,
            )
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
    tactical_suite_path: str | Path,
    device: str = "cpu",
) -> dict:
    """Read-only parent, suite, device, and policy-space compatibility check."""
    validate_seed(seed)
    device = resolve_device(device)
    checkpoint = Path(checkpoint).resolve()
    defended, ea08, tactical, bank = _sources(
        defended_suite_path, ea08_suite_path, tactical_suite_path
    )
    config, lineage, _, _, _ = _parent(checkpoint, seed, defended, ea08, tactical, bank)
    _, mixture = _training_spec(tactical)
    vec = DummyVecEnv(
        [
            lambda: D12MixtureEnv(
                defended,
                ea08,
                tactical,
                config=config,
                tactical_probability=mixture["tactical"],
            )
            for _ in range(config.n_envs)
        ]
    )
    try:
        with cpu_threads(config.torch_threads):
            vec.seed(seed)
            observed_sources: set[str] = set()
            for _ in range(64):
                observations = vec.reset()
                observed_sources.update(info["d12_source"] for info in vec.reset_infos)
                if any(not env.action_masks().any() for env in vec.envs):
                    raise ValueError("D12 reset has no legal action")
                if observed_sources == {"d08", "tactical"}:
                    break
            if observed_sources != {"d08", "tactical"}:
                raise ValueError("D12 preflight did not sample both training sources")
            model = MaskablePPO.load(checkpoint, env=vec, device=device, seed=seed)
            if training_state_identity(model) != lineage["source_training_state"]:
                raise ValueError("D12 preflight changed parent policy or optimizer")
            if not model.observation_space.contains(
                {name: value[0] for name, value in observations.items()}
            ):
                raise ValueError("D12 observation is outside the parent policy space")
            return {
                "seed": seed,
                "source_step": model.num_timesteps,
                "source_checkpoint_sha256": lineage["source_checkpoint_sha256"],
                "optimizer_loaded_intact": True,
                "reward_parameters": reward_parameters(config),
                "defended_suite_digest": defended.digest,
                "ea08_suite_digest": ea08.digest,
                "tactical_suite_digest": tactical.digest,
                "validation_bank_digest": bank["digest"],
                "mixture": mixture,
                "sampled_sources": sorted(observed_sources),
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
    parser.add_argument("--tactical-suite", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--eval-every", type=int, default=35_840)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="cpu")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    if args.preflight:
        print(
            json.dumps(
                preflight(
                    seed=args.seed,
                    checkpoint=args.checkpoint,
                    defended_suite_path=args.defended_suite,
                    ea08_suite_path=args.ea08_suite,
                    tactical_suite_path=args.tactical_suite,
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
        tactical_suite_path=args.tactical_suite,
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
