"""MM06B protocol, confirmation, and reproducible attack probes."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from engine.traces import INITIAL_VICTORY_TRACE
from rl.baselines import ModelPolicy, ScriptedPolicy, preserve_random_state
from rl.candidates import action_from_key, action_key
from rl.evaluate import evaluate, save_report, typed_action_kind
from rl.experiment import ExperimentBudget
from rl.model import CANDIDATE_SCORER, is_candidate_model_family, make_environment

VALIDATION_SEEDS = tuple(range(41000, 41025))
CONFIRMATION_SEEDS = tuple(range(42000, 42100))
PROBE_STEPS = (1, 3, 5, 7, 9, 11)
SELECTION = ["stochastic_capture_rate", "earlier_capture_turn", "fewer_capture_actions"]
PROTOCOL = {
    "version": 1,
    "validation_seeds": list(VALIDATION_SEEDS),
    "confirmation_seeds": list(CONFIRMATION_SEEDS),
    "probe_trace": "initial-victory",
    "probe_steps": list(PROBE_STEPS),
    "probe_engine_seed": 0,
    "selection": SELECTION,
    "successive_passes": 2,
    "validation_captures_required": 23,
    "final_time_reserve_seconds": 120,
    "scenario_sha256": hashlib.sha256(
        json.dumps(asdict(INITIAL_VICTORY_TRACE.scenario), sort_keys=True).encode()
    ).hexdigest(),
    "trace_keys": [
        list(action_key(action)) for action in INITIAL_VICTORY_TRACE.actions
    ],
}
CONFIRMATION_VERSION = 1


def score(summary):
    return (
        summary["capture_rate"],
        *(
            -math.inf if summary[key] is None else -summary[key]
            for key in ("mean_capture_turn", "mean_capture_actions")
        ),
    )


def record_validation(history, step, deterministic_captures, stochastic_captures):
    """Duplicate resume evaluations cannot satisfy the two-checkpoint gate."""
    if not history or step > history[-1]["step"]:
        history.append(
            {
                "step": step,
                "passed": deterministic_captures == 1 and stochastic_captures >= 23,
            }
        )
    return len(history) >= 2 and all(row["passed"] for row in history[-2:])


def _observation_digest(observation: dict[str, np.ndarray], model_family: str) -> str:
    """Identify a probe state without coupling entity models to the v3 vector."""
    if model_family == CANDIDATE_SCORER:
        return hashlib.sha256(observation["state"].tobytes()).hexdigest()
    digest = hashlib.sha256()
    for key in sorted(observation):
        value = np.ascontiguousarray(observation[key])
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(json.dumps(list(value.shape)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def attack_probes(model, config, capacity, model_family=CANDIDATE_SCORER):
    """Rebuild frozen script-prefix states; never modify the training environment."""
    if not is_candidate_model_family(model_family):
        raise ValueError("fixed-opening probes require a candidate-list model")
    with preserve_random_state(include_mps=model.device.type == "mps"), torch.no_grad():
        env = make_environment(model_family, config=config, candidate_capacity=capacity)
        try:
            obs, _ = env.reset(seed=0)
            initial_state_digest = _observation_digest(obs, model_family)
            rows = []
            script = ScriptedPolicy()
            for step in range(len(INITIAL_VICTORY_TRACE.actions)):
                mask = env.action_masks()
                if step in PROBE_STEPS:
                    tensor, _ = model.policy.obs_to_tensor(obs)
                    inputs = model.policy._inputs(tensor)
                    if model_family == CANDIDATE_SCORER:
                        state, features, masks = inputs
                        logits, _ = model.policy.network(state, features, masks)
                    else:
                        raw, _ = inputs
                        logits, _ = model.policy.network(raw)
                    distribution = model.policy.get_distribution(
                        tensor, action_masks=mask
                    )
                    probabilities = distribution.distribution.probs[0].cpu().numpy()
                    actions = []
                    mass = dict.fromkeys(("move", "melee", "ranged", "end_turn"), 0.0)
                    for index in np.flatnonzero(mask):
                        key = tuple(int(x) for x in obs["candidate_keys"][index])
                        kind = typed_action_kind(action_from_key(key))
                        probability = float(probabilities[index])
                        mass[kind] += probability
                        actions.append(
                            {
                                "key": list(key),
                                "kind": kind,
                                "logit": float(logits[0, index]),
                                "probability": probability,
                            }
                        )
                    rows.append(
                        {
                            "prefix_actions": step,
                            "mass": mass,
                            "attack_mass": mass["melee"] + mass["ranged"],
                            "actions": actions,
                        }
                    )
                index = script.choose(
                    obs,
                    mask,
                    step=step,
                    deterministic=True,
                    rng=np.random.default_rng(0),
                )
                obs, _, terminated, truncated, _ = env.step(index)
                if terminated or truncated:
                    break
            payload = {
                "initial_state_sha256": initial_state_digest,
                "protocol": PROTOCOL,
                "states": rows,
            }
            # JSON validation rejects nonfinite diagnostics immediately.
            json.dumps(payload, allow_nan=False)
            return payload
        finally:
            env.close()


def confirm_selected_checkpoint(
    checkpoint: str | Path,
    directory: str | Path,
    *,
    experiment_root: str | Path | None = None,
    experiment_max_actions: int = 500_736,
    experiment_max_seconds: float = 3_600.0,
) -> dict:
    """Run the sealed MM06B entry check and write its transferable receipt."""
    checkpoint = Path(checkpoint).resolve()
    directory = Path(directory).resolve()
    if checkpoint.name != "selected.zip" or not checkpoint.is_file():
        raise ValueError("confirmation requires a selected.zip checkpoint")
    manifest = json.loads((checkpoint.parent.parent / "manifest.json").read_text())
    selection = json.loads((checkpoint.parent.parent / "selection.json").read_text())
    policy = ModelPolicy.load(checkpoint)
    if (
        manifest.get("status") != "complete"
        or manifest.get("fixed_opening_protocol") != PROTOCOL
        or policy.model_family != CANDIDATE_SCORER
        or selection.get("step") != policy.model.num_timesteps
    ):
        raise ValueError("checkpoint is not the selected completed MM06B model")
    if directory.exists():
        raise FileExistsError(directory)
    budget = (
        None
        if experiment_root is None
        else ExperimentBudget(
            experiment_root,
            max_actions=experiment_max_actions,
            max_seconds=experiment_max_seconds,
        )
    )
    if budget is not None:
        budget._name(directory)
        if budget.summary()["remaining_seconds"] <= 0:
            raise ValueError("the MM06B wall-time cap is exhausted")
    started = perf_counter()
    directory.mkdir(parents=True, exist_ok=False)
    deterministic = evaluate(
        policy,
        sampling_seeds=CONFIRMATION_SEEDS[:1],
        deterministic=True,
        config=policy.config,
        model_family=policy.model_family,
        candidate_capacity=policy.candidate_capacity,
    )
    stochastic = evaluate(
        policy,
        sampling_seeds=CONFIRMATION_SEEDS,
        config=policy.config,
        model_family=policy.model_family,
        candidate_capacity=policy.candidate_capacity,
    )
    save_report(deterministic, directory / "deterministic")
    save_report(stochastic, directory / "stochastic")
    passed = (
        deterministic.summary["captures"] == 1 and stochastic.summary["captures"] >= 90
    )
    receipt = {
        "version": CONFIRMATION_VERSION,
        "protocol": PROTOCOL,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint_step": policy.model.num_timesteps,
        "deterministic": deterministic.summary,
        "stochastic": stochastic.summary,
        "criteria": {
            "deterministic_captures_required": 1,
            "stochastic_captures_required": 90,
        },
        "passed": passed,
    }
    (directory / "confirmation.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    if budget is not None:
        budget.charge_evaluation(directory, elapsed_seconds=perf_counter() - started)
    return receipt


def validate_confirmation(path: str | Path, checkpoint: str | Path) -> dict:
    """Validate a passing confirmation receipt against an exact checkpoint."""
    path = Path(path).resolve()
    checkpoint = Path(checkpoint).resolve()
    receipt = json.loads(path.read_text())
    if (
        receipt.get("version") != CONFIRMATION_VERSION
        or receipt.get("protocol") != PROTOCOL
        or receipt.get("checkpoint") != str(checkpoint)
        or receipt.get("checkpoint_sha256")
        != hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        or receipt.get("passed") is not True
        or receipt.get("deterministic", {}).get("episodes") != 1
        or receipt.get("deterministic", {}).get("captures") != 1
        or receipt.get("deterministic", {}).get("invalid_actions") != 0
        or receipt.get("stochastic", {}).get("episodes") != 100
        or receipt.get("stochastic", {}).get("captures", -1) < 90
        or receipt.get("stochastic", {}).get("invalid_actions") != 0
    ):
        raise ValueError("MM06B confirmation does not authorize this transfer")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Confirm the selected MM06B model")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment-root", type=Path)
    parser.add_argument("--experiment-max-actions", type=int, default=500_736)
    parser.add_argument("--experiment-max-seconds", type=float, default=3_600.0)
    args = parser.parse_args(argv)
    try:
        result = confirm_selected_checkpoint(
            args.model,
            args.output,
            experiment_root=args.experiment_root,
            experiment_max_actions=args.experiment_max_actions,
            experiment_max_seconds=args.experiment_max_seconds,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["passed"] else 1
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        parser.exit(2, f"Confirmation error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
