"""Frozen single-arm EA07 open-placement continuation launcher."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from rl.config import AgentConfig
from rl.environment_spec import ACCEPTED_SUITE_DIGEST, EnvironmentSpec, PlacementSuite
from rl.experiment import ExperimentBudget
from rl.model import ENTITY_ATTENTION_SCORER
from rl.placement_evaluate import build_cases, cases_digest
from rl.train import (
    EA07_OPEN_MAX_ACTIONS,
    EA07_OPEN_MAX_SECONDS,
    _transfer_parent,
    train,
)

VERSION = 1
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_CHECKPOINT = (
    PROJECT_ROOT / "outputs/rl/ea07-fixed-opening-20261019/entity-attention-seed0/"
    "checkpoints/selected.zip"
)
SOURCE_SHA256 = "617f20f63ee38f4920a72fb19a547f705f1d1ab953c7f5a1888df7659433f7f6"
SUITE_PATH = PROJECT_ROOT / "outputs/rl/step1-p01-placements-v1-proposal/suite.json"
SEED = 0
EVAL_EVERY = 35_840
RUN_DIRECTORY = "entity-attention-open-seed0"
PROTOCOL = {
    "version": VERSION,
    "purpose": "EA07 selected entity-attention open-placement continuation",
    "seed": SEED,
    "source_checkpoint": str(SOURCE_CHECKPOINT.relative_to(PROJECT_ROOT)),
    "source_checkpoint_sha256": SOURCE_SHA256,
    "source_selected_step": 143_360,
    "model_family": ENTITY_ATTENTION_SCORER,
    "placement_suite": str(SUITE_PATH.relative_to(PROJECT_ROOT)),
    "placement_suite_digest": ACCEPTED_SUITE_DIGEST,
    "new_training_actions": EA07_OPEN_MAX_ACTIONS,
    "eval_every": EVAL_EVERY,
    "experiment_max_actions": EA07_OPEN_MAX_ACTIONS,
    "experiment_max_seconds": EA07_OPEN_MAX_SECONDS,
    "training_mixture": {"accepted_train_placements": 0.9, "canonical": 0.1},
    "selection_banks": ["placement_validation", "canonical_validation"],
    "candidate_scorer_reference_arm": False,
    "new_maps_generated": False,
}


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _validate_inputs() -> None:
    if not SOURCE_CHECKPOINT.is_file():
        raise ValueError(f"EA07 selected checkpoint is absent: {SOURCE_CHECKPOINT}")
    digest = hashlib.sha256(SOURCE_CHECKPOINT.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError("EA07 selected checkpoint hash differs from the protocol")
    suite = PlacementSuite.load(SUITE_PATH)
    if suite.digest != ACCEPTED_SUITE_DIGEST:
        raise ValueError("accepted Step 1 suite digest differs from the protocol")
    parent, step, _, receipt, kind = _transfer_parent(
        SOURCE_CHECKPOINT,
        None,
        seed=SEED,
        config=AgentConfig(),
        environment=EnvironmentSpec.train_pool(),
        validation_case_digests={
            bank: cases_digest(build_cases(suite, bank))
            for bank in ("placement_validation", "canonical_validation")
        },
        model_family=ENTITY_ATTENTION_SCORER,
        candidate_capacity=256,
    )
    if (
        kind != "ea07-to-open-placement"
        or receipt is not None
        or step != PROTOCOL["source_selected_step"]
        or parent.get("stage") != "ea07-entity-attention"
    ):
        raise ValueError("EA07 selected checkpoint does not authorize this transfer")


def prepare_experiment(root: str | Path) -> dict:
    """Verify frozen inputs and create or check the continuation ledger."""
    _validate_inputs()
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    protocol_path = root / "ea07_open_protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != PROTOCOL:
            raise ValueError("existing open-placement protocol is incompatible")
    else:
        _write_json(protocol_path, PROTOCOL)
    budget = ExperimentBudget(
        root,
        max_actions=EA07_OPEN_MAX_ACTIONS,
        max_seconds=EA07_OPEN_MAX_SECONDS,
    )
    return {"root": str(root), "protocol": PROTOCOL, "budget": budget.initialize()}


def run_training(root: str | Path):
    """Continue the selected attention policy on the accepted placement pool."""
    prepared = prepare_experiment(root)
    root_path = Path(prepared["root"])
    return train(
        seed=SEED,
        total_timesteps=EA07_OPEN_MAX_ACTIONS,
        directory=root_path / RUN_DIRECTORY,
        config=AgentConfig(),
        eval_every=EVAL_EVERY,
        max_seconds=EA07_OPEN_MAX_SECONDS,
        transfer_from=SOURCE_CHECKPOINT,
        experiment_root=root_path,
        experiment_max_actions=EA07_OPEN_MAX_ACTIONS,
        experiment_max_seconds=EA07_OPEN_MAX_SECONDS,
        stage="ea07-entity-attention-open-placement",
        environment=EnvironmentSpec.train_pool(),
        suite_path=SUITE_PATH,
        model_family=ENTITY_ATTENTION_SCORER,
    )


def status(root: str | Path) -> dict:
    """Report the ledger and selected checkpoint without changing the experiment."""
    root = Path(root).resolve()
    protocol_path = root / "ea07_open_protocol.json"
    if not protocol_path.is_file() or json.loads(protocol_path.read_text()) != PROTOCOL:
        raise ValueError("EA07 open-placement experiment is absent or incompatible")
    directory = root / RUN_DIRECTORY
    manifest_path = directory / "manifest.json"
    selection_path = directory / "selection.json"
    manifest = (
        json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    )
    selection = (
        json.loads(selection_path.read_text()) if selection_path.is_file() else None
    )
    return {
        "ea07_open_version": VERSION,
        "root": str(root),
        "budget": ExperimentBudget(
            root,
            max_actions=EA07_OPEN_MAX_ACTIONS,
            max_seconds=EA07_OPEN_MAX_SECONDS,
        ).summary(),
        "run": {
            "status": "not_started" if manifest is None else manifest.get("status"),
            "directory": str(directory),
            "result": None if manifest is None else manifest.get("result"),
            "selected_step": None if selection is None else selection.get("step"),
            "selected_score": None if selection is None else selection.get("score"),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the frozen EA07 entity-attention placement continuation"
    )
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("command", choices=("prepare", "train", "status"))
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            payload = prepare_experiment(args.experiment_root)
        elif args.command == "train":
            payload = asdict(run_training(args.experiment_root))
            payload["directory"] = str(payload["directory"])
        else:
            payload = status(args.experiment_root)
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(2, f"EA07 open-placement error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
