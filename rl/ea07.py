"""Frozen EA07 fixed-opening comparison launcher and status report."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from rl import fixed_opening
from rl.config import AgentConfig
from rl.experiment import ExperimentBudget
from rl.model import CANDIDATE_SCORER, ENTITY_ATTENTION_SCORER
from rl.train import train

EA07_VERSION = 1
SEED = 0
ACTIONS_PER_ARM = 249_856
EVAL_EVERY = 35_840
EXPERIMENT_MAX_ACTIONS = 499_712
EXPERIMENT_MAX_SECONDS = 10_800.0
ARM_SPECS = {
    "candidate-scorer": {
        "model_family": CANDIDATE_SCORER,
        "max_seconds": 3_600.0,
        "directory": "candidate-scorer-seed0",
    },
    "entity-attention": {
        "model_family": ENTITY_ATTENTION_SCORER,
        "max_seconds": 7_200.0,
        "directory": "entity-attention-seed0",
    },
}
PROTOCOL = {
    "version": EA07_VERSION,
    "purpose": "fixed-opening entity-attention feasibility comparison",
    "seed": SEED,
    "actions_per_arm": ACTIONS_PER_ARM,
    "eval_every": EVAL_EVERY,
    "experiment_max_actions": EXPERIMENT_MAX_ACTIONS,
    "experiment_max_seconds": EXPERIMENT_MAX_SECONDS,
    "fixed_opening_protocol": fixed_opening.PROTOCOL,
    "stop_on_success": False,
    "arms": ARM_SPECS,
    "sealed_final_banks_opened": False,
}


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def prepare_experiment(root: str | Path) -> dict:
    """Create or verify the frozen protocol and shared action/time ledger."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    protocol_path = root / "ea07_protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != PROTOCOL:
            raise ValueError("existing EA07 protocol differs from the frozen contract")
    else:
        _write_json(protocol_path, PROTOCOL)
    budget = ExperimentBudget(
        root,
        max_actions=EXPERIMENT_MAX_ACTIONS,
        max_seconds=EXPERIMENT_MAX_SECONDS,
    )
    return {"root": str(root), "protocol": PROTOCOL, "budget": budget.initialize()}


def run_arm(root: str | Path, arm: str):
    """Run one fresh arm with every EA07 control supplied by this launcher."""
    if arm not in ARM_SPECS:
        raise ValueError(f"EA07 arm must be one of {tuple(ARM_SPECS)}")
    prepared = prepare_experiment(root)
    root_path = Path(prepared["root"])
    spec = ARM_SPECS[arm]
    output = root_path / spec["directory"]
    result = train(
        seed=SEED,
        total_timesteps=ACTIONS_PER_ARM,
        directory=output,
        config=AgentConfig(),
        eval_every=EVAL_EVERY,
        validation_seeds=fixed_opening.VALIDATION_SEEDS,
        max_seconds=spec["max_seconds"],
        experiment_root=root_path,
        experiment_max_actions=EXPERIMENT_MAX_ACTIONS,
        experiment_max_seconds=EXPERIMENT_MAX_SECONDS,
        stage=f"ea07-{arm}",
        model_family=spec["model_family"],
        fixed_opening_diagnostic=True,
        fixed_opening_stop_on_success=False,
    )
    return result


def _earliest_gate_step(history: list[dict]) -> int | None:
    for previous, current in zip(history, history[1:]):
        if previous.get("passed") is True and current.get("passed") is True:
            return int(current["step"])
    return None


def status(root: str | Path) -> dict:
    """Read progress without creating or modifying experiment files."""
    root = Path(root).resolve()
    protocol_path = root / "ea07_protocol.json"
    if not protocol_path.is_file() or json.loads(protocol_path.read_text()) != PROTOCOL:
        raise ValueError("EA07 experiment is absent or has an incompatible protocol")
    budget = ExperimentBudget(
        root,
        max_actions=EXPERIMENT_MAX_ACTIONS,
        max_seconds=EXPERIMENT_MAX_SECONDS,
    ).summary()
    arms = {}
    for name, spec in ARM_SPECS.items():
        directory = root / spec["directory"]
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            arms[name] = {"status": "not_started", "directory": str(directory)}
            continue
        manifest = json.loads(manifest_path.read_text())
        gate_path = directory / "learning_gate.json"
        gate = json.loads(gate_path.read_text()) if gate_path.is_file() else None
        selection_path = directory / "selection.json"
        selection = (
            json.loads(selection_path.read_text()) if selection_path.is_file() else None
        )
        arms[name] = {
            "status": manifest.get("status"),
            "directory": str(directory),
            "model_family": manifest.get("model", {}).get("family"),
            "result": manifest.get("result"),
            "selected_step": None if selection is None else selection.get("step"),
            "earliest_gate_step": None
            if gate is None
            else _earliest_gate_step(gate.get("history", [])),
            "gate_passed": None if gate is None else gate.get("passed"),
        }
    return {
        "ea07_version": EA07_VERSION,
        "root": str(root),
        "budget": budget,
        "arms": arms,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the frozen EA07 comparison")
    parser.add_argument("--experiment-root", type=Path, required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare")
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--arm", choices=tuple(ARM_SPECS), required=True)
    subparsers.add_parser("status")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            payload = prepare_experiment(args.experiment_root)
        elif args.command == "train":
            payload = asdict(run_arm(args.experiment_root, args.arm))
            payload["directory"] = str(payload["directory"])
        else:
            payload = status(args.experiment_root)
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(2, f"EA07 error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
