"""MM06B protocol and reproducible, evaluation-only attack probes."""

import hashlib
import json
import math
from dataclasses import asdict

import numpy as np
import torch

from engine.traces import INITIAL_VICTORY_TRACE
from rl.baselines import ScriptedPolicy, preserve_random_state
from rl.candidates import action_from_key, action_key
from rl.evaluate import typed_action_kind
from rl.model import CANDIDATE_SCORER, make_environment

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


def attack_probes(model, config, capacity):
    """Rebuild frozen script-prefix states; never modify the training environment."""
    with preserve_random_state(), torch.no_grad():
        env = make_environment(
            CANDIDATE_SCORER, config=config, candidate_capacity=capacity
        )
        try:
            obs, _ = env.reset(seed=0)
            initial_state_digest = hashlib.sha256(obs["state"].tobytes()).hexdigest()
            rows = []
            script = ScriptedPolicy()
            for step in range(len(INITIAL_VICTORY_TRACE.actions)):
                mask = env.action_masks()
                if step in PROBE_STEPS:
                    tensor, _ = model.policy.obs_to_tensor(obs)
                    state, features, masks = model.policy._inputs(tensor)
                    logits, _ = model.policy.network(state, features, masks)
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
