"""Bounded, masked PPO training on the canonical Civ-RL benchmark."""

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from rl import fixed_opening
from rl.baselines import ModelPolicy, cpu_threads
from rl.candidates import DEFAULT_CANDIDATE_CAPACITY, action_from_key
from rl.config import (
    REWARD_PRESETS,
    AgentConfig,
    contracts_compatible_for_entity_upgrade,
    validate_seed,
)
from rl.device import DEVICE_CHOICES, check_finite_training_state, resolve_device
from rl.ea08_evaluate import (
    build_cases as build_ea08_cases,
)
from rl.ea08_evaluate import (
    cases_digest as ea08_cases_digest,
)
from rl.ea08_evaluate import (
    evaluate_suite as evaluate_ea08_suite,
)
from rl.ea08_evaluate import (
    save_report as save_ea08_report,
)
from rl.ea08_evaluate import (
    selection_score as ea08_selection_score,
)
from rl.entity_observation import entity_action_from_key
from rl.environment_spec import (
    CORE_TERRAIN_PROFILES,
    EA08Suite,
    EnvironmentSpec,
    PlacementSuite,
    TerrainSuite,
)
from rl.evaluate import (
    SEED_BANKS,
    action_kind,
    evaluate,
    save_report,
    selection_score,
    typed_action_kind,
)
from rl.experiment import ExperimentBudget
from rl.model import (
    CANDIDATE_SCORER,
    ENTITY_ATTENTION_SCORER,
    LEGACY_MLP,
    MODEL_FAMILIES,
    is_candidate_model_family,
    make_environment,
    make_model,
    model_contract_versions,
    model_identity_from_manifest,
    model_metadata,
)
from rl.placement_evaluate import (
    build_cases,
    build_terrain_profile_cases,
    build_terrain_profiles_cases,
    cases_digest,
    evaluate_cases,
    mountain_selection_score,
    placement_selection_score,
    save_placement_report,
    terrain_selection_score,
    terrain_subset_selection_score,
)
from rl.provenance import package_version
from rl.rewards import reward_parameters

MM06C_MAX_ACTIONS = 990_208
MM06C_MAX_SECONDS = 7_200.0
EA07_OPEN_MAX_ACTIONS = 249_856
EA07_OPEN_MAX_SECONDS = 7_200.0
EA08_MAX_ACTIONS = 260_096
EA08_MAX_SECONDS = 7_200.0
EA08_VALIDATION_SEEDS = tuple(range(80_800, 80_810))
EA08_SOURCE_STEP = 393_216
EA08_SOURCE_SHA256 = "b4bd24a24d7f6f39af8f2c284ce2e15d6b852d92bcbe7e8cb50a64fc24bc2dec"
MM06D_SOURCE_STEP = 343_040
MM06D_SOURCE_SHA256 = "1404823ec948d876b6bea4193818f72c18e5f69aead5cfd1180d7f3173c4c90a"
MM06E_SOURCE_STEP = 592_896
MM06E_SOURCE_SHA256 = "dd17ccc1f19c029eb25d7ecb21f8c82ea3b557ffb46a3288d6eb99f7fc647a01"


def _validation_cases(
    environment: EnvironmentSpec,
    suite: PlacementSuite | None,
    terrain_suite: TerrainSuite | None,
    ea08_suite: EA08Suite | None = None,
) -> dict[str, tuple]:
    """Build exactly the validation banks selected by an environment contract."""
    if environment.mode == "ea08_train_pool":
        if ea08_suite is None:
            raise ValueError("EA08 validation requires its frozen suite")
        cases = build_ea08_cases(ea08_suite, "validation")
        return {
            category: tuple(case for case in cases if case.category == category)
            for category in ("layout_generalization", "size_interpolation")
        }
    if suite is None:
        return {}
    if environment.mode == "terrain_mountain_train_pool":
        if terrain_suite is None:
            raise ValueError("mountain validation requires a terrain suite")
        return {
            "mountain_validation": build_terrain_profile_cases(
                suite, "terrain_validation", terrain_suite, "mountains"
            )
        }
    if environment.mode == "terrain_core_train_pool":
        if terrain_suite is None:
            raise ValueError("core-terrain validation requires a terrain suite")
        return {
            "core_terrain_validation": build_terrain_profiles_cases(
                suite,
                "terrain_validation",
                terrain_suite,
                CORE_TERRAIN_PROFILES,
            )
        }
    if terrain_suite is not None:
        return {
            bank: build_cases(suite, bank, terrain_suite)
            for bank in (
                "terrain_validation",
                "open_regression_validation",
                "canonical_terrain_validation",
            )
        }
    return {
        bank: build_cases(suite, bank)
        for bank in ("placement_validation", "canonical_validation")
    }


def _new_pending() -> dict:
    return {
        "task": 0.0,
        "shaping": 0.0,
        "total": 0.0,
        "discounted_task": 0.0,
        "discounted_shaping": 0.0,
        "discounted_total": 0.0,
        "actions": 0,
        "reached_zero_hp": False,
        "action_counts": {kind: 0 for kind in ("move", "melee", "ranged", "end_turn")},
    }


def _logged_action_kind(info: dict, model_family: str) -> str:
    key = info.get("selected_action_key")
    if key is None:
        return action_kind(info["action_id"])
    decoder = (
        entity_action_from_key
        if model_family == ENTITY_ATTENTION_SCORER
        else action_from_key
    )
    return typed_action_kind(decoder(key))


@dataclass(frozen=True, slots=True)
class TrainingResult:
    directory: Path
    requested_timesteps: int
    actual_timesteps: int
    start_timesteps: int
    cumulative_timesteps: int
    optimizer_updates: int
    elapsed_seconds: float
    training_seconds: float
    evaluation_seconds: float
    actions_per_second: float
    completed_episodes: int
    invalid_actions: int
    evaluations: int
    stopped_for_time: bool

    def to_dict(self) -> dict:
        return {
            "directory": str(self.directory),
            "requested_timesteps": self.requested_timesteps,
            "actual_timesteps": self.actual_timesteps,
            "start_timesteps": self.start_timesteps,
            "cumulative_timesteps": self.cumulative_timesteps,
            "optimizer_updates": self.optimizer_updates,
            "elapsed_seconds": self.elapsed_seconds,
            "training_seconds": self.training_seconds,
            "evaluation_seconds": self.evaluation_seconds,
            "actions_per_second": self.actions_per_second,
            "completed_episodes": self.completed_episodes,
            "invalid_actions": self.invalid_actions,
            "evaluations": self.evaluations,
            "stopped_for_time": self.stopped_for_time,
        }


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _state_digest(value: object) -> str:
    """Stable digest for nested Torch optimizer and policy state."""
    digest = hashlib.sha256()

    def update(item: object) -> None:
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(b"tensor")
            digest.update(str(tensor.dtype).encode())
            digest.update(json.dumps(list(tensor.shape)).encode())
            digest.update(tensor.numpy().tobytes())
        elif isinstance(item, np.ndarray):
            array = np.ascontiguousarray(item)
            digest.update(b"array")
            digest.update(str(array.dtype).encode())
            digest.update(json.dumps(list(array.shape)).encode())
            digest.update(array.tobytes())
        elif isinstance(item, dict):
            digest.update(b"dict")
            for key in sorted(item, key=lambda candidate: repr(candidate)):
                update(key)
                update(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(type(item).__name__.encode())
            for child in item:
                update(child)
        else:
            digest.update(type(item).__name__.encode())
            digest.update(json.dumps(item, sort_keys=True, allow_nan=False).encode())

    update(value)
    return digest.hexdigest()


def training_state_identity(model: MaskablePPO) -> dict:
    """Identify weights and optimizer slots without depending on zip bytes."""
    return {
        "policy_sha256": _state_digest(model.policy.state_dict()),
        "optimizer_sha256": _state_digest(model.policy.optimizer.state_dict()),
        "num_timesteps": model.num_timesteps,
        "optimizer_updates": model._n_updates,
    }


def _provenance() -> dict:
    root = Path(__file__).resolve().parents[1]

    def git(*args: str) -> str | None:
        result = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=False
        )
        return result.stdout.strip() if result.returncode == 0 else None

    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--short"),
        "uv_lock_sha256": hashlib.sha256((root / "uv.lock").read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            name: package_version(name)
            for name in (
                "numpy",
                "gymnasium",
                "stable-baselines3",
                "sb3-contrib",
                "torch",
                "tensorboard",
            )
        },
    }


def _resume_parent(
    checkpoint: Path,
    *,
    seed: int,
    config: AgentConfig,
    validation_seeds: tuple[int, ...],
    environment: EnvironmentSpec = EnvironmentSpec(),
    validation_case_digests: dict | None = None,
    model_family: str = LEGACY_MLP,
    candidate_capacity: int = DEFAULT_CANDIDATE_CAPACITY,
    fixed_opening_diagnostic: bool = False,
    fixed_opening_stop_on_success: bool = True,
) -> tuple[dict, tuple]:
    if checkpoint.name != "latest.zip" or not checkpoint.is_file():
        raise ValueError("resume from a completed run's latest.zip checkpoint")
    parent = json.loads((checkpoint.parent.parent / "manifest.json").read_text())
    parent_family, parent_capacity = model_identity_from_manifest(parent)
    if parent.get("status") != "complete":
        raise ValueError("parent training run must be complete")
    if (
        parent.get("seed") != seed
        or parent.get("fixed_opening_protocol")
        != (fixed_opening.PROTOCOL if fixed_opening_diagnostic else None)
        or parent.get(
            "fixed_opening_stop_on_success",
            parent.get("fixed_opening_protocol") is not None,
        )
        != (fixed_opening_stop_on_success if fixed_opening_diagnostic else False)
        or not contracts_compatible_for_entity_upgrade(
            parent.get("contract_versions"),
            model_contract_versions(
                model_family, observation_version=environment.observation_version
            ),
        )
        or parent_family != model_family
        or (
            is_candidate_model_family(model_family)
            and parent_capacity != candidate_capacity
        )
        or AgentConfig.from_dict(parent["config"]) != config
        or tuple(parent.get("validation_seeds", ())) != validation_seeds
        or EnvironmentSpec.from_dict(
            parent.get("environment_spec", EnvironmentSpec().to_dict())
        )
        != environment
        or parent.get("validation_case_digests") != validation_case_digests
        or (
            environment.mode
            in (
                "terrain_train_pool",
                "terrain_mountain_train_pool",
                "terrain_core_train_pool",
            )
            and parent.get("suite_digests")
            != {
                "placement": environment.placement_suite_digest,
                "terrain": environment.suite_digest,
            }
        )
        or (
            environment.mode == "ea08_train_pool"
            and parent.get("suite_digests") != {"ea08": environment.suite_digest}
        )
    ):
        raise ValueError(
            "parent seed, config, contracts, and validation bank must match"
        )
    selection = json.loads((checkpoint.parent.parent / "selection.json").read_text())
    score = tuple(-math.inf if item is None else item for item in selection["score"])
    if (
        len(score)
        != (
            7
            if environment.mode == "ea08_train_pool"
            else 6
            if environment.mode == "terrain_train_pool"
            else 4
            if environment.mode
            in ("terrain_mountain_train_pool", "terrain_core_train_pool")
            else 5
            if environment.mode == "train_pool"
            else 3
        )
        or not (checkpoint.parent / "selected.zip").is_file()
    ):
        raise ValueError("parent run lacks a valid selected checkpoint")
    return parent, score


def _transfer_parent(
    checkpoint: Path,
    confirmation: Path | None,
    *,
    seed: int,
    config: AgentConfig,
    environment: EnvironmentSpec,
    validation_case_digests: dict | None,
    model_family: str,
    candidate_capacity: int,
) -> tuple[dict, int, dict, dict | None, str]:
    """Authorize one explicit candidate-policy curriculum transition."""
    if checkpoint.name != "selected.zip" or not checkpoint.is_file():
        raise ValueError("curriculum transfer requires selected.zip")
    parent = json.loads((checkpoint.parent.parent / "manifest.json").read_text())
    parent_family, parent_capacity = model_identity_from_manifest(parent)
    source_environment = EnvironmentSpec.from_dict(parent["environment_spec"])
    common_mismatch_without_seed = (
        parent.get("status") != "complete"
        or AgentConfig.from_dict(parent["config"]) != config
        or parent_family != model_family
        or (
            is_candidate_model_family(parent_family)
            and parent_capacity != candidate_capacity
        )
        or not validation_case_digests
    )
    common_mismatch = common_mismatch_without_seed or parent.get("seed") != seed
    selection = json.loads((checkpoint.parent.parent / "selection.json").read_text())
    source_model = MaskablePPO.load(checkpoint, device="cpu")
    source_step = selection.get("step")
    if source_step != source_model.num_timesteps:
        raise ValueError("selected checkpoint step differs from source selection")
    if environment == EnvironmentSpec.train_pool():
        if parent_family == CANDIDATE_SCORER:
            if (
                common_mismatch
                or confirmation is None
                or parent.get("fixed_opening_protocol") != fixed_opening.PROTOCOL
                or source_environment != EnvironmentSpec()
            ):
                raise ValueError(
                    "checkpoint or target does not match the MM06C transfer"
                )
            receipt = fixed_opening.validate_confirmation(confirmation, checkpoint)
            if receipt.get("checkpoint_step") != source_step:
                raise ValueError("confirmation step differs from selected checkpoint")
            kind = "mm06b-to-mm06c"
        elif parent_family == ENTITY_ATTENTION_SCORER:
            gate_path = checkpoint.parent.parent / "learning_gate.json"
            gate = json.loads(gate_path.read_text()) if gate_path.is_file() else {}
            if (
                common_mismatch
                or confirmation is not None
                or parent.get("stage") != "ea07-entity-attention"
                or parent.get("fixed_opening_protocol") != fixed_opening.PROTOCOL
                or parent.get("fixed_opening_stop_on_success") is not False
                or source_environment != EnvironmentSpec()
                or gate.get("passed") is not True
            ):
                raise ValueError(
                    "checkpoint or target does not match the EA07 open-placement transfer"
                )
            receipt = None
            kind = "ea07-to-open-placement"
        else:
            raise ValueError(
                "checkpoint or target does not allow an open-placement transfer"
            )
    elif environment == EnvironmentSpec.mountain_train_pool():
        checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if (
            common_mismatch
            or confirmation is not None
            or parent.get("fixed_opening_protocol") is not None
            or source_environment != EnvironmentSpec.train_pool()
            or parent.get("suite_digests")
            != {"placement": source_environment.suite_digest, "terrain": None}
            or set(validation_case_digests) != {"mountain_validation"}
            or source_step != MM06D_SOURCE_STEP
            or checkpoint_sha256 != MM06D_SOURCE_SHA256
        ):
            raise ValueError("checkpoint or target does not match the MM06D transfer")
        receipt = None
        kind = "mm06c-to-mm06d"
    elif environment == EnvironmentSpec.core_terrain_train_pool():
        checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if (
            common_mismatch
            or confirmation is not None
            or parent.get("fixed_opening_protocol") is not None
            or source_environment != EnvironmentSpec.mountain_train_pool()
            or parent.get("suite_digests")
            != {
                "placement": source_environment.placement_suite_digest,
                "terrain": source_environment.suite_digest,
            }
            or set(validation_case_digests) != {"core_terrain_validation"}
            or source_step != MM06E_SOURCE_STEP
            or checkpoint_sha256 != MM06E_SOURCE_SHA256
        ):
            raise ValueError("checkpoint or target does not match the MM06E transfer")
        receipt = None
        kind = "mm06d-to-mm06e"
    elif environment == EnvironmentSpec.ea08_train_pool():
        checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        seed1_lineage = False
        transfer = parent.get("transfer")
        if parent.get("seed") == 1 and isinstance(transfer, dict):
            fixed_checkpoint = Path(transfer.get("source_checkpoint", "")).resolve()
            fixed_manifest_path = fixed_checkpoint.parent.parent / "manifest.json"
            fixed_selection_path = fixed_checkpoint.parent.parent / "selection.json"
            fixed_gate_path = fixed_checkpoint.parent.parent / "learning_gate.json"
            if (
                transfer.get("kind") == "ea07-to-open-placement"
                and transfer.get("loaded_intact") is True
                and fixed_checkpoint.is_file()
                and transfer.get("source_environment_spec")
                == EnvironmentSpec().to_dict()
                and transfer.get("target_environment_spec")
                == parent.get("environment_spec")
                and transfer.get("source_checkpoint_sha256")
                == hashlib.sha256(fixed_checkpoint.read_bytes()).hexdigest()
                and fixed_manifest_path.is_file()
                and fixed_selection_path.is_file()
                and fixed_gate_path.is_file()
            ):
                fixed_manifest = json.loads(fixed_manifest_path.read_text())
                fixed_selection = json.loads(fixed_selection_path.read_text())
                fixed_gate = json.loads(fixed_gate_path.read_text())
                seed1_lineage = (
                    fixed_checkpoint.name == "selected.zip"
                    and transfer.get("source_step") == fixed_selection.get("step")
                    and fixed_manifest.get("status") == "complete"
                    and fixed_manifest.get("seed") == 1
                    and fixed_manifest.get("stage") == "ea07-entity-attention"
                    and fixed_manifest.get("environment_spec")
                    == EnvironmentSpec().to_dict()
                    and fixed_manifest.get("fixed_opening_protocol")
                    == fixed_opening.PROTOCOL
                    and fixed_manifest.get("fixed_opening_stop_on_success") is False
                    and fixed_gate.get("passed") is True
                    and model_identity_from_manifest(fixed_manifest)[0]
                    == ENTITY_ATTENTION_SCORER
                )
        source_is_pinned_seed0 = (
            parent.get("seed") == 0
            and source_step == EA08_SOURCE_STEP
            and checkpoint_sha256 == EA08_SOURCE_SHA256
        )
        if (
            common_mismatch_without_seed
            or confirmation is not None
            or parent_family != ENTITY_ATTENTION_SCORER
            or source_environment != EnvironmentSpec.train_pool()
            or parent.get("stage") != "ea07-entity-attention-open-placement"
            or parent.get("suite_digests")
            != {"placement": source_environment.suite_digest, "terrain": None}
            or set(validation_case_digests)
            != {"layout_generalization", "size_interpolation"}
            or not (source_is_pinned_seed0 or seed1_lineage)
            or not contracts_compatible_for_entity_upgrade(
                parent.get("contract_versions"),
                model_contract_versions(model_family),
            )
        ):
            raise ValueError("checkpoint or target does not match the EA08 transfer")
        receipt = None
        kind = "ea07-to-ea08"
    else:
        raise ValueError("target environment does not allow a curriculum transfer")
    return (
        parent,
        source_step,
        training_state_identity(source_model),
        receipt,
        kind,
    )


class TrainingMonitor(BaseCallback):
    """Fail on bad masks, record complete episodes, and evaluate after updates."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        directory: Path,
        seed: int,
        eval_every: int,
        validation_seeds: tuple[int, ...],
        environment: EnvironmentSpec = EnvironmentSpec(),
        suite: PlacementSuite | None = None,
        terrain_suite: TerrainSuite | None = None,
        validation_terrain_suite: TerrainSuite | None = None,
        ea08_suite: EA08Suite | None = None,
        max_seconds: float | None,
        started: float,
        model_family: str = LEGACY_MLP,
        candidate_capacity: int = DEFAULT_CANDIDATE_CAPACITY,
        fixed_opening_diagnostic: bool = False,
        fixed_opening_stop_on_success: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.directory = directory
        self.seed = seed
        self.eval_every = eval_every
        self.validation_seeds = validation_seeds
        self.environment = environment
        self.suite = suite
        self.terrain_suite = terrain_suite
        self.validation_terrain_suite = validation_terrain_suite or terrain_suite
        self.ea08_suite = ea08_suite
        self.max_seconds = max_seconds
        self.started = started
        self.model_family = model_family
        self.candidate_capacity = candidate_capacity
        self.fixed_opening_diagnostic = fixed_opening_diagnostic
        self.fixed_opening_stop_on_success = fixed_opening_stop_on_success
        self.validation_history = []
        self.stopped_for_success = False
        self.next_eval = eval_every
        self.evaluations = 0
        self.evaluation_seconds = 0.0
        self.completed_episodes = 0
        self.invalid_actions = 0
        self.stopped_for_time = False
        self.best_score: tuple | None = None
        self.recent = deque(maxlen=100)
        self.pending = [_new_pending() for _ in range(config.n_envs)]
        self.episode_file = (directory / "episodes.csv").open("w", newline="")
        self.episode_writer = csv.DictWriter(
            self.episode_file,
            fieldnames=(
                "timesteps",
                "environment",
                "engine_seed",
                "layout_id",
                "split",
                "suite_digest",
                "scenario_family",
                "terrain_layout_id",
                "base_placement_id",
                "terrain_suite_digest",
                "placement_suite_digest",
                "distance_stratum",
                "terrain_profile",
                "hill_count",
                "mountain_count",
                "river_edge_count",
                "ea08_category",
                "board_width",
                "board_height",
                "roster_size",
                "outcome",
                "turn",
                "actions",
                "task_return",
                "shaping_return",
                "total_return",
                "discounted_task_return",
                "discounted_shaping_return",
                "discounted_total_return",
                "outcome_score",
                "reward_compensation",
                "move_actions",
                "melee_actions",
                "ranged_actions",
                "end_turn_actions",
                "city_hp",
                "alive_attackers",
                "unit_hp",
                "zero_hp_uncaptured",
                "reached_zero_hp_uncaptured",
            ),
        )
        self.episode_writer.writeheader()

    def close(self) -> None:
        self.episode_file.close()

    def evaluate_checkpoint(self) -> None:
        started = perf_counter()
        step = self.model.num_timesteps
        check_finite_training_state(self.model)
        if step > 0:
            self.model.save(self.directory / "checkpoints" / "latest.zip")
        checkpoint = (
            self.directory
            / "checkpoints"
            / ("latest.zip" if step > 0 else "initial.zip")
        )
        policy = ModelPolicy(
            self.model,
            label=f"checkpoint-seed-{self.seed}",
            config=self.config,
            environment=self.environment,
            model_family=self.model_family,
            candidate_capacity=self.candidate_capacity,
            checkpoint_identity=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        )
        parent = self.directory / "validation" / f"step-{step:09d}"
        validation_cases = _validation_cases(
            self.environment,
            self.suite,
            self.validation_terrain_suite,
            self.ea08_suite,
        )
        if self.environment.mode == "ea08_train_pool":
            variable = evaluate_ea08_suite(
                policy,
                self.ea08_suite,
                split="validation",
            )
            canonical_deterministic = evaluate(
                policy,
                sampling_seeds=self.validation_seeds[:1],
                deterministic=True,
                config=self.config,
            )
            canonical_stochastic = evaluate(
                policy,
                sampling_seeds=self.validation_seeds,
                config=self.config,
            )
            save_ea08_report(variable, parent / "variable")
            save_report(canonical_deterministic, parent / "canonical-deterministic")
            save_report(canonical_stochastic, parent / "canonical-stochastic")
            canonical_summary = {
                "deterministic": canonical_deterministic.summary,
                "stochastic": canonical_stochastic.summary,
            }
            score = ea08_selection_score(variable, canonical_summary)
            layout = variable.summary["category"]["layout_generalization"]
            capture_rate = layout["stochastic"]["capture_rate"]
            deterministic_captures = layout["deterministic"]["captures"]
            criteria = [
                "canonical_retention_gate",
                "layout_deterministic_rate",
                "layout_stochastic_rate",
                "interpolation_deterministic_rate",
                "interpolation_stochastic_rate",
                "earlier_successful_turn",
                "fewer_successful_actions",
            ]
        elif self.environment.mode == "terrain_mountain_train_pool":
            mountain = evaluate_cases(
                policy,
                self.suite,
                validation_cases["mountain_validation"],
                config=self.config,
                terrain_suite=self.validation_terrain_suite,
            )
            save_placement_report(mountain, parent / "mountains")
            score = mountain_selection_score(mountain)
            capture_rate = mountain.summary["stochastic"]["capture_rate"]
            deterministic_captures = mountain.summary["deterministic"]["captures"]
            criteria = [
                "mountain_deterministic_rate",
                "mountain_stochastic_rate",
                "earlier_successful_turn",
                "fewer_successful_actions",
            ]
        elif self.environment.mode == "terrain_core_train_pool":
            core_terrain = evaluate_cases(
                policy,
                self.suite,
                validation_cases["core_terrain_validation"],
                config=self.config,
                terrain_suite=self.validation_terrain_suite,
            )
            save_placement_report(core_terrain, parent / "terrain-core")
            score = terrain_subset_selection_score(core_terrain, CORE_TERRAIN_PROFILES)
            capture_rate = core_terrain.summary["stochastic"]["capture_rate"]
            deterministic_captures = core_terrain.summary["deterministic"]["captures"]
            criteria = [
                "core_terrain_deterministic_rate",
                "core_terrain_stochastic_rate",
                "earlier_successful_turn",
                "fewer_successful_actions",
            ]
        elif self.environment.mode == "terrain_train_pool":
            terrain = evaluate_cases(
                policy,
                self.suite,
                validation_cases["terrain_validation"],
                config=self.config,
                terrain_suite=self.validation_terrain_suite,
            )
            open_regression = evaluate_cases(
                policy,
                self.suite,
                validation_cases["open_regression_validation"],
                config=self.config,
            )
            canonical = evaluate_cases(
                policy,
                self.suite,
                validation_cases["canonical_terrain_validation"],
                config=self.config,
            )
            save_placement_report(terrain, parent / "terrain")
            save_placement_report(open_regression, parent / "open")
            save_placement_report(canonical, parent / "canonical")
            score = terrain_selection_score(terrain, open_regression, canonical)
            capture_rate = terrain.summary["stochastic"]["capture_rate"]
            deterministic_captures = terrain.summary["deterministic"]["captures"]
            criteria = [
                "canonical_retention_gate",
                "open_regression_retention_gate",
                "terrain_deterministic_rate",
                "terrain_stochastic_rate",
                "earlier_successful_turn",
                "fewer_successful_actions",
            ]
        elif self.environment.mode == "train_pool":
            placement = evaluate_cases(
                policy,
                self.suite,
                validation_cases["placement_validation"],
                config=self.config,
            )
            canonical = evaluate_cases(
                policy,
                self.suite,
                validation_cases["canonical_validation"],
                config=self.config,
            )
            save_placement_report(placement, parent / "placement")
            save_placement_report(canonical, parent / "canonical")
            score = placement_selection_score(placement, canonical)
            capture_rate = placement.summary["stochastic"]["capture_rate"]
            deterministic_captures = placement.summary["deterministic"]["captures"]
            criteria = [
                "canonical_retention_gate",
                "placement_deterministic_rate",
                "placement_stochastic_rate",
                "earlier_successful_turn",
                "fewer_successful_actions",
            ]
        else:
            deterministic = evaluate(
                policy,
                sampling_seeds=self.validation_seeds[:1],
                deterministic=True,
                config=self.config,
            )
            stochastic = evaluate(
                policy, sampling_seeds=self.validation_seeds, config=self.config
            )
            save_report(deterministic, parent / "deterministic")
            save_report(stochastic, parent / "stochastic")
            score = selection_score(deterministic, stochastic)
            capture_rate = stochastic.summary["capture_rate"]
            deterministic_captures = deterministic.summary["captures"]
            criteria = [
                "deterministic_capture",
                "stochastic_capture_rate",
                "earlier_capture_turn",
            ]
            if self.fixed_opening_diagnostic:
                score = fixed_opening.score(stochastic.summary)
                criteria = fixed_opening.SELECTION
                gate_passed = fixed_opening.record_validation(
                    self.validation_history,
                    step,
                    deterministic_captures,
                    stochastic.summary["captures"],
                )
                self.stopped_for_success = (
                    gate_passed and self.fixed_opening_stop_on_success
                )
                _write_json(
                    self.directory / "learning_gate.json",
                    {
                        "history": self.validation_history,
                        "passed": gate_passed,
                        "stopped_training": self.stopped_for_success,
                    },
                )
                _write_json(
                    parent / "attack_probes.json",
                    fixed_opening.attack_probes(
                        self.model,
                        self.config,
                        self.candidate_capacity,
                        self.model_family,
                    ),
                )
        if self.best_score is None or score > self.best_score:
            self.best_score = score
            self.model.save(self.directory / "checkpoints" / "selected.zip")
            _write_json(
                self.directory / "selection.json",
                {
                    "step": step,
                    "criteria": criteria,
                    "score": [None if x == -math.inf else x for x in score],
                    "validation_seeds": list(self.validation_seeds),
                    "validation_case_digests": None
                    if self.suite is None and self.ea08_suite is None
                    else {
                        bank: ea08_cases_digest(cases)
                        if self.environment.mode == "ea08_train_pool"
                        else cases_digest(cases)
                        for bank, cases in validation_cases.items()
                    },
                },
            )
        self.evaluations += 1
        self.evaluation_seconds += perf_counter() - started
        self.logger.record("civ/validation_capture_rate", capture_rate)
        self.logger.record(
            "civ/validation_deterministic_capture", deterministic_captures
        )

    def _on_rollout_start(self) -> None:
        # The previous rollout has been optimized; evaluate its updated weights.
        if self.num_timesteps >= self.next_eval:
            self.evaluate_checkpoint()
            self.next_eval = self.num_timesteps + self.eval_every

    def _on_step(self) -> bool:
        infos = self.locals["infos"]
        for index, (info, reward, done) in enumerate(
            zip(infos, self.locals["rewards"], self.locals["dones"])
        ):
            if info["invalid_action"]:
                self.invalid_actions += 1
                raise RuntimeError("masked training requested an invalid action")
            row = self.pending[index]
            row["task"] += info["task_reward"]
            row["shaping"] += info["shaping_reward"]
            row["total"] += float(reward)
            row["actions"] += 1
            weight = self.config.gamma ** (row["actions"] - 1)
            row["discounted_task"] += weight * info["task_reward"]
            row["discounted_shaping"] += weight * info["shaping_reward"]
            row["discounted_total"] += weight * float(reward)
            kind = _logged_action_kind(info, self.model_family)
            row["action_counts"][kind] += 1
            row["reached_zero_hp"] |= bool(info["city_active"] and info["city_hp"] == 0)
            if done:
                if not info["outcome"]:
                    raise RuntimeError(
                        "training episode ended without an engine outcome"
                    )
                if self.config.reward_preset == "turn-damage-v2" and not math.isclose(
                    row["discounted_task"], info["outcome_score"], abs_tol=1e-9
                ):
                    raise RuntimeError(
                        "discounted task return differs from outcome score"
                    )
                if not math.isclose(row["discounted_shaping"], 0.0, abs_tol=1e-9):
                    raise RuntimeError(
                        "complete-episode potential shaping did not telescope"
                    )
                self.episode_writer.writerow(
                    {
                        "timesteps": self.num_timesteps,
                        "environment": index,
                        "engine_seed": info["engine_seed"],
                        "layout_id": info["layout_id"],
                        "split": info["split"],
                        "suite_digest": info["suite_digest"],
                        "scenario_family": info["scenario_family"],
                        "terrain_layout_id": info["terrain_layout_id"],
                        "base_placement_id": info["base_placement_id"],
                        "terrain_suite_digest": info["terrain_suite_digest"],
                        "placement_suite_digest": info["placement_suite_digest"],
                        "distance_stratum": info["distance_stratum"],
                        "terrain_profile": info["terrain_profile"],
                        "hill_count": info["hill_count"],
                        "mountain_count": info["mountain_count"],
                        "river_edge_count": info["river_edge_count"],
                        "ea08_category": info["ea08_category"],
                        "board_width": info["board_width"],
                        "board_height": info["board_height"],
                        "roster_size": info["roster_size"],
                        "outcome": info["outcome"],
                        "turn": info["turn"],
                        "actions": row["actions"],
                        "task_return": row["task"],
                        "shaping_return": row["shaping"],
                        "total_return": row["total"],
                        "discounted_task_return": row["discounted_task"],
                        "discounted_shaping_return": row["discounted_shaping"],
                        "discounted_total_return": row["discounted_total"],
                        "outcome_score": info["outcome_score"],
                        "reward_compensation": info["reward_compensation"],
                        "move_actions": row["action_counts"]["move"],
                        "melee_actions": row["action_counts"]["melee"],
                        "ranged_actions": row["action_counts"]["ranged"],
                        "end_turn_actions": row["action_counts"]["end_turn"],
                        "city_hp": info["city_hp"],
                        "alive_attackers": info["alive_attackers"],
                        "unit_hp": json.dumps(info["unit_hp"]),
                        "zero_hp_uncaptured": bool(
                            info["city_active"] and info["city_hp"] == 0
                        ),
                        "reached_zero_hp_uncaptured": row["reached_zero_hp"],
                    }
                )
                self.episode_file.flush()
                self.completed_episodes += 1
                self.recent.append(
                    (
                        info["is_success"],
                        info["outcome"] == "turn_limit",
                        row["actions"],
                        row["task"],
                        row["shaping"],
                        row["total"],
                        row["reached_zero_hp"],
                    )
                )
                self.pending[index] = _new_pending()
        if self.recent:
            self.logger.record(
                "civ/capture_rate_last_100", np.mean([x[0] for x in self.recent])
            )
            self.logger.record(
                "civ/timeout_rate_last_100", np.mean([x[1] for x in self.recent])
            )
            self.logger.record(
                "civ/episode_actions_last_100", np.mean([x[2] for x in self.recent])
            )
            self.logger.record(
                "civ/episode_task_return_last_100", np.mean([x[3] for x in self.recent])
            )
            self.logger.record(
                "civ/episode_shaping_return_last_100",
                np.mean([x[4] for x in self.recent]),
            )
            self.logger.record(
                "civ/episode_return_last_100", np.mean([x[5] for x in self.recent])
            )
            self.logger.record(
                "civ/reached_zero_hp_uncaptured_last_100",
                np.mean([x[6] for x in self.recent]),
            )
        self.logger.record("civ/invalid_actions", self.invalid_actions)
        action_masks = self.locals.get("action_masks")
        if action_masks is not None:
            counts = np.asarray(action_masks, dtype=np.float64).sum(axis=1)
            self.logger.record("civ/legal_candidates_mean", float(counts.mean()))
            obs_tensor = self.locals.get("obs_tensor")
            if obs_tensor is not None:
                with torch.no_grad():
                    distribution = self.model.policy.get_distribution(
                        obs_tensor, action_masks=action_masks
                    )
                    entropy = distribution.entropy().detach().cpu().numpy()
                denominator = np.log(np.maximum(counts, 2))
                normalized = np.where(counts > 1, entropy / denominator, 0.0)
                self.logger.record(
                    "civ/normalized_legal_entropy", float(normalized.mean())
                )
        if (
            self.max_seconds is not None
            and self.model._n_updates > 0
            and perf_counter() - self.started >= self.max_seconds
        ):
            self.stopped_for_time = True
            return False
        return not self.stopped_for_success


def train(
    *,
    seed: int,
    total_timesteps: int,
    directory: str | Path,
    config: AgentConfig = AgentConfig(),
    eval_every: int = 25_000,
    validation_seeds: tuple[int, ...] = SEED_BANKS["validation"],
    max_seconds: float | None = None,
    resume_from: str | Path | None = None,
    transfer_from: str | Path | None = None,
    transfer_confirmation: str | Path | None = None,
    experiment_root: str | Path | None = None,
    experiment_max_actions: int = 3_000_000,
    experiment_max_seconds: float = 7_200.0,
    stage: str = "standalone",
    environment: EnvironmentSpec = EnvironmentSpec(),
    suite_path: str | Path | None = None,
    terrain_suite_path: str | Path | None = None,
    validation_terrain_suite_path: str | Path | None = None,
    ea08_suite_path: str | Path | None = None,
    model_family: str = LEGACY_MLP,
    candidate_capacity: int = DEFAULT_CANDIDATE_CAPACITY,
    fixed_opening_diagnostic: bool = False,
    fixed_opening_stop_on_success: bool = True,
    device: str = "cpu",
) -> TrainingResult:
    """Train one labeled segment; preserve its checkpoints and budget charge."""
    validate_seed(seed)
    device = resolve_device(device)
    if fixed_opening_diagnostic and (
        not is_candidate_model_family(model_family)
        or environment != EnvironmentSpec()
        or validation_seeds != fixed_opening.VALIDATION_SEEDS
        or config.reward_preset != "turn-damage-v2"
    ):
        raise ValueError(
            "fixed-opening diagnostics require a candidate-list model, canonical "
            "environment, reward v2, and frozen seeds"
        )
    if type(fixed_opening_stop_on_success) is not bool:
        raise ValueError("fixed-opening stop-on-success must be boolean")
    if not fixed_opening_diagnostic and not fixed_opening_stop_on_success:
        raise ValueError("stop-on-success only applies to fixed-opening diagnostics")
    model_contract_versions(
        model_family, observation_version=environment.observation_version
    )
    if type(candidate_capacity) is not int or candidate_capacity <= 0:
        raise ValueError("candidate capacity must be a positive integer")
    validate_seed(seed + config.n_envs - 1)
    if type(total_timesteps) is not int or total_timesteps <= 0:
        raise ValueError("total_timesteps must be a positive integer")
    if type(eval_every) is not int or eval_every <= 0:
        raise ValueError("eval_every must be a positive integer")
    if not validation_seeds or len(set(validation_seeds)) != len(validation_seeds):
        raise ValueError("validation seeds must be nonempty and unique")
    for sample_seed in validation_seeds:
        validate_seed(sample_seed)
    if set(validation_seeds) & set(SEED_BANKS["final"]):
        raise ValueError("the final seed bank is reserved for R06 confirmation")
    if max_seconds is not None and (
        type(max_seconds) not in (int, float)
        or not math.isfinite(max_seconds)
        or max_seconds <= 0
    ):
        raise ValueError("max_seconds must be finite and positive")
    if environment.mode not in (
        "canonical",
        "train_pool",
        "terrain_train_pool",
        "terrain_mountain_train_pool",
        "terrain_core_train_pool",
        "ea08_train_pool",
    ):
        raise ValueError("training supports canonical or an accepted training pool")
    if environment.mode == "canonical" and (
        suite_path is not None
        or terrain_suite_path is not None
        or validation_terrain_suite_path is not None
        or ea08_suite_path is not None
    ):
        raise ValueError("canonical training cannot receive suite paths")
    if environment.mode == "train_pool" and (
        suite_path is None
        or terrain_suite_path is not None
        or validation_terrain_suite_path is not None
        or ea08_suite_path is not None
    ):
        raise ValueError("placement training requires exactly one suite path")
    if environment.mode in (
        "terrain_train_pool",
        "terrain_mountain_train_pool",
        "terrain_core_train_pool",
    ) and (suite_path is None or terrain_suite_path is None):
        raise ValueError("terrain training requires both accepted suite paths")
    if environment.mode == "ea08_train_pool" and (
        ea08_suite_path is None
        or suite_path is not None
        or terrain_suite_path is not None
        or validation_terrain_suite_path is not None
        or model_family != ENTITY_ATTENTION_SCORER
    ):
        raise ValueError(
            "EA08 training requires exactly its suite and entity-attention model"
        )
    if environment.mode != "ea08_train_pool" and ea08_suite_path is not None:
        raise ValueError("EA08 suite path requires EA08 training mode")
    suite = None if suite_path is None else PlacementSuite.load(suite_path)
    terrain_suite = (
        None
        if terrain_suite_path is None
        else TerrainSuite.load(terrain_suite_path, suite_path)
    )
    if validation_terrain_suite_path is not None and terrain_suite is None:
        raise ValueError("a comparison validation suite requires terrain training")
    validation_terrain_suite = (
        terrain_suite
        if validation_terrain_suite_path is None
        else TerrainSuite.load(validation_terrain_suite_path, suite_path)
    )
    ea08_suite = None if ea08_suite_path is None else EA08Suite.load(ea08_suite_path)
    validation_cases = _validation_cases(
        environment, suite, validation_terrain_suite, ea08_suite
    )
    validation_case_digests = (
        None
        if suite is None and ea08_suite is None
        else {
            bank: ea08_cases_digest(cases)
            if environment.mode == "ea08_train_pool"
            else cases_digest(cases)
            for bank, cases in validation_cases.items()
        }
    )
    directory = Path(directory).resolve()
    if directory.exists():
        raise FileExistsError(directory)
    if resume_from is not None and transfer_from is not None:
        raise ValueError("resume and transfer checkpoints are mutually exclusive")
    if transfer_from is None and transfer_confirmation is not None:
        raise ValueError("transfer confirmation requires a transfer checkpoint")
    transferring = transfer_from is not None
    selected_checkpoint = transfer_from if transferring else resume_from
    checkpoint = (
        None if selected_checkpoint is None else Path(selected_checkpoint).resolve()
    )
    parent_manifest = None
    inherited_score = None
    transfer_record = None
    source_training_state = None
    start_timesteps = 0
    if transferring:
        (
            parent_manifest,
            start_timesteps,
            source_training_state,
            confirmation_receipt,
            transfer_kind,
        ) = _transfer_parent(
            checkpoint,
            None
            if transfer_confirmation is None
            else Path(transfer_confirmation).resolve(),
            seed=seed,
            config=config,
            environment=environment,
            validation_case_digests=validation_case_digests,
            model_family=model_family,
            candidate_capacity=candidate_capacity,
        )
        transfer_record = {
            "version": {
                "mm06b-to-mm06c": 1,
                "mm06c-to-mm06d": 2,
                "mm06d-to-mm06e": 3,
                "ea07-to-open-placement": 4,
                "ea07-to-ea08": 5,
            }[transfer_kind],
            "kind": transfer_kind,
            "source_environment_spec": parent_manifest["environment_spec"],
            "target_environment_spec": environment.to_dict(),
            "source_checkpoint": str(checkpoint),
            "source_checkpoint_sha256": hashlib.sha256(
                checkpoint.read_bytes()
            ).hexdigest(),
            "source_step": start_timesteps,
            "source_training_state": source_training_state,
            "confirmation": None
            if transfer_confirmation is None
            else str(Path(transfer_confirmation).resolve()),
            "confirmation_sha256": None
            if transfer_confirmation is None
            else hashlib.sha256(
                Path(transfer_confirmation).resolve().read_bytes()
            ).hexdigest(),
            "confirmation_captures": None
            if confirmation_receipt is None
            else {
                "deterministic": confirmation_receipt["deterministic"]["captures"],
                "stochastic": confirmation_receipt["stochastic"]["captures"],
            },
            "source_experiment_root": parent_manifest.get("experiment_root"),
            "source_transfer": parent_manifest.get("transfer")
            if transfer_kind in ("mm06c-to-mm06d", "mm06d-to-mm06e", "ea07-to-ea08")
            else None,
            "loaded_training_state": None,
            "loaded_intact": False,
        }
    elif checkpoint is not None:
        parent_manifest, inherited_score = _resume_parent(
            checkpoint,
            seed=seed,
            config=config,
            validation_seeds=validation_seeds,
            environment=environment,
            validation_case_digests=validation_case_digests,
            model_family=model_family,
            candidate_capacity=candidate_capacity,
            fixed_opening_diagnostic=fixed_opening_diagnostic,
            fixed_opening_stop_on_success=fixed_opening_stop_on_success,
        )
        start_timesteps = parent_manifest["result"]["cumulative_timesteps"]
        if fixed_opening_diagnostic and parent_manifest.get("stopped_for_success"):
            raise ValueError(
                "MM06B learning gate already passed; evaluate the selected checkpoint"
            )
        transfer_record = parent_manifest.get("transfer")
    if transfer_record is not None:
        expected_budget = (
            (EA08_MAX_ACTIONS, EA08_MAX_SECONDS)
            if transfer_record["kind"] == "ea07-to-ea08"
            else (EA07_OPEN_MAX_ACTIONS, EA07_OPEN_MAX_SECONDS)
            if transfer_record["kind"] == "ea07-to-open-placement"
            else (MM06C_MAX_ACTIONS, MM06C_MAX_SECONDS)
        )
        if (
            experiment_root is None
            or (experiment_max_actions, experiment_max_seconds) != expected_budget
        ):
            raise ValueError(
                "curriculum continuation requires its exact experiment ledger"
            )
    segment_seed = (
        seed
        if checkpoint is None
        else (seed + start_timesteps) % (2**32 - config.n_envs)
    )
    budget = None
    if experiment_root is not None:
        budget = ExperimentBudget(
            experiment_root,
            max_actions=experiment_max_actions,
            max_seconds=experiment_max_seconds,
        )
        if (
            transferring
            and transfer_record.get("kind") in ("mm06c-to-mm06d", "mm06d-to-mm06e")
            and transfer_record["source_experiment_root"] is not None
            and budget.root != Path(transfer_record["source_experiment_root"]).resolve()
        ):
            raise ValueError("terrain curriculum must reuse its experiment ledger")
        if (
            checkpoint is not None
            and not transferring
            and not checkpoint.is_relative_to(budget.root)
        ):
            raise ValueError("resume checkpoint must belong to this experiment")
        if transfer_record is not None and not transferring:
            origin = Path(transfer_record["budget"]["experiment_root"]).resolve()
            if budget.root != origin:
                raise ValueError(
                    "curriculum resume must use its original experiment ledger"
                )
        remaining_seconds = budget.claim(
            directory,
            seed=seed,
            stage=stage,
            requested_actions=total_timesteps,
            rollout_size=config.n_envs * config.n_steps,
        )
        max_seconds = (
            min(max_seconds, remaining_seconds) if max_seconds else remaining_seconds
        )
        if fixed_opening_diagnostic:
            max_seconds = max(0.001, max_seconds - 120)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "checkpoints").mkdir()
    (directory / "validation").mkdir()
    if transfer_record is not None and transferring:
        transfer_record["target_stage"] = stage
        transfer_record["budget"] = {
            "max_new_actions": experiment_max_actions,
            "max_charged_seconds": experiment_max_seconds,
            "experiment_root": None if budget is None else str(budget.root),
        }
    target_contract = model_contract_versions(
        model_family, observation_version=environment.observation_version
    )
    source_contract = (
        None if parent_manifest is None else parent_manifest["contract_versions"]
    )
    manifest = {
        "version": 4
        if ea08_suite is not None
        else 3
        if terrain_suite is not None
        else 2,
        "status": "running",
        "seed": seed,
        "segment_seed": segment_seed,
        "initial_environment_seeds": [segment_seed + i for i in range(config.n_envs)],
        "start_timesteps": start_timesteps,
        "requested_timesteps": total_timesteps,
        "stage": stage,
        "transfer": transfer_record,
        "fixed_opening_protocol": fixed_opening.PROTOCOL
        if fixed_opening_diagnostic
        else None,
        "fixed_opening_stop_on_success": fixed_opening_stop_on_success
        if fixed_opening_diagnostic
        else False,
        "experiment_root": None if budget is None else str(budget.root),
        "parent_checkpoint": None if checkpoint is None else str(checkpoint),
        "parent_checkpoint_sha256": None
        if checkpoint is None
        else hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "contract_transition": None
        if source_contract is None or source_contract == target_contract
        else {
            "from": source_contract,
            "to": target_contract,
            "changed_fields": sorted(
                key
                for key, value in target_contract.items()
                if source_contract.get(key) != value
            ),
        },
        "reward_contract_transition": None
        if source_contract is None
        or source_contract["reward"] == target_contract["reward"]
        else {
            "from": source_contract["reward"],
            "to": target_contract["reward"],
        },
        "eval_every": eval_every,
        "validation_seeds": list(validation_seeds),
        "environment_spec": environment.to_dict(),
        "suite_path": None if suite is None else str(suite.path),
        "terrain_suite_path": None
        if terrain_suite is None
        else str(terrain_suite.path),
        "ea08_suite_path": None if ea08_suite is None else str(ea08_suite.path),
        "validation_terrain_suite_path": None
        if validation_terrain_suite is terrain_suite
        else str(validation_terrain_suite.path),
        "suite_digests": {"ea08": ea08_suite.digest}
        if ea08_suite is not None
        else {
            "placement": None if suite is None else suite.digest,
            "terrain": None if terrain_suite is None else terrain_suite.digest,
        },
        "validation_case_digests": validation_case_digests,
        "validation_terrain_suite_digest": None
        if validation_terrain_suite is terrain_suite
        else validation_terrain_suite.digest,
        "config": config.to_dict(),
        "device": device,
        "reward_parameters": reward_parameters(config),
        "contract_versions": target_contract,
        "model": model_metadata(
            model_family,
            candidate_capacity=candidate_capacity,
            hidden_sizes=config.hidden_sizes,
        ),
        "scenario": "initial-siege"
        if suite is None and ea08_suite is None
        else "ea08-variable-plain-v1"
        if ea08_suite is not None
        else "terrain-siege-v1"
        if terrain_suite is not None
        else "open-siege-placements-v1",
        "scenario_version": 1,
        "checkpoint_selection": (
            fixed_opening.SELECTION
            if fixed_opening_diagnostic
            else [
                "deterministic_capture",
                "stochastic_capture_rate",
                "earlier_capture_turn",
            ]
            if suite is None and ea08_suite is None
            else [
                "canonical_retention_gate",
                "layout_deterministic_rate",
                "layout_stochastic_rate",
                "interpolation_deterministic_rate",
                "interpolation_stochastic_rate",
                "earlier_successful_turn",
                "fewer_successful_actions",
            ]
            if ea08_suite is not None
            else [
                "mountain_deterministic_rate",
                "mountain_stochastic_rate",
                "earlier_successful_turn",
                "fewer_successful_actions",
            ]
            if environment.mode == "terrain_mountain_train_pool"
            else [
                "core_terrain_deterministic_rate",
                "core_terrain_stochastic_rate",
                "earlier_successful_turn",
                "fewer_successful_actions",
            ]
            if environment.mode == "terrain_core_train_pool"
            else [
                "canonical_retention_gate",
                "open_regression_retention_gate",
                "terrain_deterministic_rate",
                "terrain_stochastic_rate",
                "earlier_successful_turn",
                "fewer_successful_actions",
            ]
            if terrain_suite is not None
            else [
                "canonical_retention_gate",
                "placement_deterministic_rate",
                "placement_stochastic_rate",
                "earlier_successful_turn",
                "fewer_successful_actions",
            ]
        ),
        "resume_semantics": "weight/optimizer continuation in a new run; rollout and RNG trajectory restart, so bitwise uninterrupted equivalence is not claimed",
        "provenance": _provenance(),
    }
    _write_json(directory / "manifest.json", manifest)
    started = perf_counter()
    previous_threads = torch.get_num_threads()
    vec = None
    monitor = None
    model = None
    budget_finished = False
    try:
        with cpu_threads(config.torch_threads):
            vec = DummyVecEnv(
                [
                    lambda: make_environment(
                        model_family,
                        config=config,
                        environment=environment,
                        suite=suite,
                        terrain_suite=terrain_suite,
                        ea08_suite=ea08_suite,
                        candidate_capacity=candidate_capacity,
                    )
                    for _ in range(config.n_envs)
                ]
            )
            if checkpoint is None:
                model = make_model(
                    model_family,
                    vec,
                    config=config,
                    seed=segment_seed,
                    candidate_capacity=candidate_capacity,
                    device=device,
                )
            else:
                model = MaskablePPO.load(
                    checkpoint, env=vec, device=device, seed=segment_seed
                )
                if model.num_timesteps != start_timesteps:
                    raise ValueError(
                        "resume checkpoint step count differs from manifest"
                    )
                if transferring:
                    loaded_state = training_state_identity(model)
                    if loaded_state != source_training_state:
                        raise ValueError(
                            "curriculum transfer changed source weights or optimizer state"
                        )
                    manifest["transfer"]["loaded_training_state"] = loaded_state
                    manifest["transfer"]["loaded_intact"] = True
            manifest["model"] = model_metadata(
                model_family,
                candidate_capacity=candidate_capacity,
                model=model,
                hidden_sizes=config.hidden_sizes,
            )
            _write_json(directory / "manifest.json", manifest)
            starting_updates = model._n_updates
            model.set_logger(configure(str(directory / "logs"), ["csv", "tensorboard"]))
            model.save(directory / "checkpoints" / "initial.zip")
            monitor = TrainingMonitor(
                config=config,
                directory=directory,
                seed=seed,
                eval_every=eval_every,
                validation_seeds=validation_seeds,
                environment=environment,
                suite=suite,
                terrain_suite=terrain_suite,
                validation_terrain_suite=validation_terrain_suite,
                ea08_suite=ea08_suite,
                max_seconds=max_seconds,
                started=started,
                model_family=model_family,
                candidate_capacity=candidate_capacity,
                fixed_opening_diagnostic=fixed_opening_diagnostic,
                fixed_opening_stop_on_success=fixed_opening_stop_on_success,
            )
            monitor.init_callback(model)
            monitor.next_eval = start_timesteps + eval_every
            if checkpoint is not None and not transferring:
                if fixed_opening_diagnostic:
                    monitor.validation_history = json.loads(
                        (checkpoint.parent.parent / "learning_gate.json").read_text()
                    )["history"]
                monitor.best_score = inherited_score
                shutil.copy2(
                    checkpoint.parent / "selected.zip",
                    directory / "checkpoints" / "selected.zip",
                )
                inherited_selection = json.loads(
                    (checkpoint.parent.parent / "selection.json").read_text()
                )
                inherited_selection["inherited_from"] = str(checkpoint.parent.parent)
                _write_json(directory / "selection.json", inherited_selection)
            monitor.evaluate_checkpoint()
            initial_evaluation_seconds = monitor.evaluation_seconds
            learning_started = perf_counter()
            model.learn(
                total_timesteps=total_timesteps,
                callback=monitor,
                reset_num_timesteps=checkpoint is None,
            )
            learning_seconds = perf_counter() - learning_started
            evaluation_during_learning = (
                monitor.evaluation_seconds - initial_evaluation_seconds
            )
            model.save(directory / "checkpoints" / "latest.zip")
            if monitor.evaluations == 1 or model.num_timesteps != (
                monitor.next_eval - eval_every
            ):
                monitor.evaluate_checkpoint()
            # SB3 normally dumps training losses at the next rollout. Flush the
            # last update as well, including one-rollout smoke runs.
            model.logger.dump(step=model.num_timesteps)
            elapsed = perf_counter() - started
            training_seconds = learning_seconds - evaluation_during_learning
            segment_actions = model.num_timesteps - start_timesteps
            result = TrainingResult(
                directory,
                total_timesteps,
                segment_actions,
                start_timesteps,
                model.num_timesteps,
                model._n_updates - starting_updates,
                elapsed,
                training_seconds,
                monitor.evaluation_seconds,
                segment_actions / training_seconds,
                monitor.completed_episodes,
                monitor.invalid_actions,
                monitor.evaluations,
                monitor.stopped_for_time,
            )
            manifest["status"] = "complete"
            manifest["stopped_for_success"] = monitor.stopped_for_success
            manifest["result"] = result.to_dict()
            _write_json(directory / "manifest.json", manifest)
            if budget is not None:
                budget.finish(
                    directory,
                    actual_actions=segment_actions,
                    elapsed_seconds=elapsed,
                    status="complete",
                )
                budget_finished = True
            return result
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        _write_json(directory / "manifest.json", manifest)
        if budget is not None and not budget_finished:
            budget.finish(
                directory,
                actual_actions=0
                if model is None
                else max(0, model.num_timesteps - start_timesteps),
                elapsed_seconds=perf_counter() - started,
                status="failed",
            )
        raise
    finally:
        if monitor is not None:
            monitor.close()
        if vec is not None:
            vec.close()
        assert torch.get_num_threads() == previous_threads


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train masked PPO on initial-siege")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--fixed-opening-diagnostic", action="store_true")
    parser.add_argument(
        "--fixed-opening-continue-after-success",
        action="store_true",
        help="continue fixed-opening training after its two-checkpoint gate passes",
    )
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-every", type=int, default=25_000)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="cpu")
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument("--resume-from", type=Path)
    continuation.add_argument("--transfer-from", type=Path)
    parser.add_argument(
        "--transfer-confirmation",
        type=Path,
        help="MM06B receipt required only for canonical-to-placement transfer",
    )
    parser.add_argument("--experiment-root", type=Path)
    parser.add_argument("--experiment-max-actions", type=int, default=3_000_000)
    parser.add_argument("--experiment-max-seconds", type=float, default=7_200.0)
    parser.add_argument(
        "--suite", type=Path, help="accepted Step 1 suite; enables placement training"
    )
    parser.add_argument(
        "--terrain-suite",
        type=Path,
        help="accepted Step 2 suite; requires --suite and enables terrain training",
    )
    parser.add_argument(
        "--validation-terrain-suite",
        type=Path,
        help="frozen MM06 comparison suite used only for terrain validation",
    )
    parser.add_argument(
        "--ea08-suite",
        type=Path,
        help="frozen variable-size suite; enables EA08 entity-attention training",
    )
    parser.add_argument(
        "--terrain-profile",
        choices=("mountains", "core"),
        help="train on an accepted Step 2 terrain-profile curriculum",
    )
    parser.add_argument("--stage", default="standalone")
    parser.add_argument("--model-family", choices=MODEL_FAMILIES, default=LEGACY_MLP)
    parser.add_argument(
        "--candidate-capacity", type=int, default=DEFAULT_CANDIDATE_CAPACITY
    )
    parser.add_argument(
        "--reward-preset", choices=REWARD_PRESETS, default="turn-damage-v2"
    )
    args = parser.parse_args(argv)
    if args.terrain_profile and args.terrain_suite is None:
        parser.error("--terrain-profile requires --terrain-suite")
    if args.ea08_suite is not None and (
        args.suite is not None
        or args.terrain_suite is not None
        or args.model_family != ENTITY_ATTENTION_SCORER
    ):
        parser.error("--ea08-suite requires entity_attention_scorer and no other suite")
    try:
        result = train(
            seed=args.seed,
            fixed_opening_diagnostic=args.fixed_opening_diagnostic,
            fixed_opening_stop_on_success=not args.fixed_opening_continue_after_success,
            validation_seeds=EA08_VALIDATION_SEEDS
            if args.ea08_suite
            else fixed_opening.VALIDATION_SEEDS
            if args.fixed_opening_diagnostic
            else SEED_BANKS["validation"],
            total_timesteps=args.steps,
            directory=args.output,
            eval_every=args.eval_every,
            max_seconds=args.max_seconds,
            resume_from=args.resume_from,
            transfer_from=args.transfer_from,
            transfer_confirmation=args.transfer_confirmation,
            experiment_root=args.experiment_root,
            experiment_max_actions=args.experiment_max_actions,
            experiment_max_seconds=args.experiment_max_seconds,
            stage=args.stage,
            config=AgentConfig(reward_preset=args.reward_preset),
            environment=EnvironmentSpec.ea08_train_pool()
            if args.ea08_suite
            else EnvironmentSpec.mountain_train_pool()
            if args.terrain_profile == "mountains"
            else EnvironmentSpec.core_terrain_train_pool()
            if args.terrain_profile == "core"
            else EnvironmentSpec.terrain_train_pool()
            if args.terrain_suite
            else EnvironmentSpec.train_pool()
            if args.suite
            else EnvironmentSpec(),
            suite_path=args.suite,
            terrain_suite_path=args.terrain_suite,
            validation_terrain_suite_path=args.validation_terrain_suite,
            ea08_suite_path=args.ea08_suite,
            model_family=args.model_family,
            candidate_capacity=args.candidate_capacity,
            device=args.device,
        )
        print(json.dumps(result.to_dict(), indent=2, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(2, f"Training error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
