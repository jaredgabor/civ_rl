"""Audited, optimizer-preserving EA08 checkpoint handoff for defended play.

This prepares a model and vector environment; it does not start training.
The D07 trainer can replace the fixed proof scenario with its defended suite
while retaining the same source validation and identity checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from engine.defended_scenarios import make_defended_city_scenario
from engine.scenarios import ScenarioSpec
from engine.scripted_defender import DefenderPolicy
from engine.types import Owner
from replay.codec import canonical_json, encode_scenario
from rl.config import AgentConfig, validate_seed
from rl.entity_env import EntityCivSiegeEnv, entity_contract_versions
from rl.environment_spec import EnvironmentSpec
from rl.model import ENTITY_ATTENTION_SCORER, model_identity_from_manifest
from rl.rewards import reward_parameters
from rl.train import training_state_identity

DEFENDED_TRANSFER_VERSION = 1
EA08_ENTITY_CONTRACT = {
    "config": 2,
    "observation": 5,
    "entity_schema": 1,
    "objective_schema": 1,
    "action": 3,
    "descriptor": 2,
    "action_key": 2,
    "candidate_order": 1,
    "candidate_snapshot": 2,
    "reward": 3,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source(checkpoint: Path) -> tuple[MaskablePPO, dict, dict, AgentConfig]:
    if checkpoint.name != "selected.zip" or not checkpoint.is_file():
        raise ValueError("D06 requires a selected.zip EA08 checkpoint")
    run = checkpoint.parent.parent
    manifest_path = run / "manifest.json"
    selection_path = run / "selection.json"
    if not manifest_path.is_file() or not selection_path.is_file():
        raise ValueError("selected checkpoint lacks its manifest or selection")
    manifest = json.loads(manifest_path.read_text())
    selection = json.loads(selection_path.read_text())
    family, capacity = model_identity_from_manifest(manifest)
    if (
        manifest.get("status") != "complete"
        or manifest.get("stage") != "ea08-variable-pilot"
        or family != ENTITY_ATTENTION_SCORER
        or capacity != 256
        or EnvironmentSpec.from_dict(manifest["environment_spec"]).mode
        != "ea08_train_pool"
        or manifest.get("contract_versions") != EA08_ENTITY_CONTRACT
    ):
        raise ValueError("checkpoint is not a completed selected EA08 entity pilot")
    config = AgentConfig.from_dict(manifest["config"])
    if manifest.get("reward_parameters") != reward_parameters(config):
        raise ValueError("EA08 parent reward parameters differ from its config")
    model = MaskablePPO.load(checkpoint, device="cpu")
    if (
        selection.get("step") != model.num_timesteps
        or not 0 < model.num_timesteps <= manifest["result"]["cumulative_timesteps"]
        or model._n_updates <= 0
        or not model.policy.optimizer.state_dict()["state"]
        or model.n_envs != config.n_envs
        or model.n_steps != config.n_steps
        or model.batch_size != config.batch_size
        or model.n_epochs != config.n_epochs
        or model.gamma != config.gamma
        or model.gae_lambda != config.gae_lambda
        or model.ent_coef != config.ent_coef
        or model.vf_coef != config.vf_coef
        or model.max_grad_norm != config.max_grad_norm
    ):
        raise ValueError("EA08 selected step, optimizer, or config is inconsistent")
    return model, manifest, selection, config


def load_defended_continuation(
    checkpoint: str | Path,
    scenario: ScenarioSpec,
    *,
    target_seed: int,
    defender_policy: DefenderPolicy | None = None,
) -> tuple[MaskablePPO, DummyVecEnv, dict]:
    """Load exact EA08 policy/optimizer state into a seeded defended vector env.

    The receipt is suitable for a D07 manifest. The checkpoint is not mutated;
    a later `learn` must use `reset_num_timesteps=False` and a new run directory.
    """
    validate_seed(target_seed)
    if not isinstance(scenario, ScenarioSpec) or not any(
        unit.owner == Owner.DEFENDER for unit in scenario.units
    ):
        raise ValueError("D06 proof scenario requires a defender unit")
    checkpoint = Path(checkpoint).resolve()
    source, manifest, selection, config = _source(checkpoint)
    validate_seed(target_seed + config.n_envs - 1)
    target_contract = entity_contract_versions()
    if target_contract["reward"] != EA08_ENTITY_CONTRACT["reward"] or {
        key
        for key in target_contract
        if target_contract[key] != EA08_ENTITY_CONTRACT[key]
    } != {"observation", "entity_schema", "action", "candidate_snapshot"}:
        raise ValueError("D05 entity/reward migration no longer matches D06")
    env = DummyVecEnv(
        [
            lambda: EntityCivSiegeEnv(
                scenario=scenario,
                config=config,
                defender_policy=defender_policy,
            )
            for _ in range(config.n_envs)
        ]
    )
    try:
        if (
            source.observation_space != env.observation_space
            or source.action_space != env.action_space
        ):
            raise ValueError("EA08 and defended policy tensor spaces differ")
        source_state = training_state_identity(source)
        env.seed(target_seed)
        env.reset()
        loaded = MaskablePPO.load(checkpoint, env=env, device="cpu", seed=target_seed)
        loaded_state = training_state_identity(loaded)
        if loaded_state != source_state or loaded.n_envs != config.n_envs:
            raise ValueError("defended load changed model or optimizer state")
        scenario_digest = hashlib.sha256(
            canonical_json(encode_scenario(scenario)).encode()
        ).hexdigest()
        receipt = {
            "version": DEFENDED_TRANSFER_VERSION,
            "kind": "ea08-to-defended-city",
            "resume_semantics": (
                "exact policy and optimizer state; new environment and rollout RNG; "
                "not bitwise-equivalent to uninterrupted EA08 training"
            ),
            "source_checkpoint": str(checkpoint),
            "source_checkpoint_sha256": _sha256(checkpoint),
            "source_manifest_sha256": _sha256(
                checkpoint.parent.parent / "manifest.json"
            ),
            "source_selection_sha256": _sha256(
                checkpoint.parent.parent / "selection.json"
            ),
            "source_seed": manifest["seed"],
            "source_segment_seed": manifest["segment_seed"],
            "source_initial_environment_seeds": manifest["initial_environment_seeds"],
            "target_seed": target_seed,
            "target_initial_environment_seeds": [
                target_seed + index for index in range(config.n_envs)
            ],
            "source_selected_step": selection["step"],
            "source_run_cumulative_step": manifest["result"]["cumulative_timesteps"],
            "source_training_state": source_state,
            "loaded_training_state": loaded_state,
            "optimizer_loaded_intact": True,
            "policy_spaces_identical": True,
            "source_contract_versions": EA08_ENTITY_CONTRACT,
            "target_contract_versions": target_contract,
            "reward_parameters": reward_parameters(config),
            "reward_contract_unchanged": True,
            "model": manifest["model"],
            "config": config.to_dict(),
            "target_scenario": scenario.name,
            "target_scenario_sha256": scenario_digest,
            "target_defender_policy": None
            if defender_policy is None
            else defender_policy.value,
        }
        return loaded, env, receipt
    except BaseException:
        env.close()
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scenario-seed", type=int, required=True)
    parser.add_argument("--target-seed", type=int, required=True)
    parser.add_argument("--attacker-count", type=int, default=3)
    parser.add_argument("--width", type=int, default=6)
    parser.add_argument("--height", type=int, default=6)
    parser.add_argument(
        "--defender-policy", choices=[item.value for item in DefenderPolicy]
    )
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args(argv)
    scenario = make_defended_city_scenario(
        args.scenario_seed,
        attacker_count=args.attacker_count,
        width=args.width,
        height=args.height,
    )
    policy = (
        None if args.defender_policy is None else DefenderPolicy(args.defender_policy)
    )
    _, env, receipt = load_defended_continuation(
        args.checkpoint, scenario, target_seed=args.target_seed, defender_policy=policy
    )
    env.close()
    payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.receipt is None:
        print(payload, end="")
    else:
        if args.receipt.exists():
            raise FileExistsError(args.receipt)
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
