"""Reproducible Step 2 contract, witness, and checkpoint preflight audits."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from replay.codec import decode_action as decode_replay_action
from rl.actions import encode_action
from rl.env import CivSiegeEnv
from rl.environment_spec import EnvironmentSpec, PlacementSuite, TerrainSuite
from rl.evaluate import action_kind
from rl.terrain_layouts import PROFILES


def audit_contracts(
    placement_suite_path: str | Path,
    terrain_suite_path: str | Path,
    witness_path: str | Path,
) -> dict:
    """Replay every admitted witness through the public RL boundary."""
    placement = PlacementSuite.load(placement_suite_path)
    terrain = TerrainSuite.load(terrain_suite_path, placement_suite_path)
    witness_payload = json.loads(Path(witness_path).read_text())
    witnesses = {row["layout_id"]: row for row in witness_payload.get("witnesses", ())}
    if witness_payload.get("suite_digest") != terrain.digest or set(witnesses) != {
        layout.layout_id for layout in terrain.layouts
    }:
        raise ValueError("witness identities do not match the accepted terrain suite")
    actions = Counter()
    profiles = Counter()
    maximum_task_error = 0.0
    maximum_shaping_error = 0.0
    invalid_state_checks = 0
    for split in ("train", "validation", "final"):
        env = CivSiegeEnv(
            environment=EnvironmentSpec.terrain_fixed(split),
            suite=placement,
            terrain_suite=terrain,
        )
        try:
            for layout in terrain.for_split(split):
                observation, info = env.reset(
                    options={"layout_id": layout.layout_id, "engine_seed": 0}
                )
                if (
                    observation.shape != (193,)
                    or not np.isfinite(observation).all()
                    or info["terrain_profile"] != layout.profile
                ):
                    raise RuntimeError("opening observation or metadata audit failed")
                if profiles[layout.profile] == 0:
                    mask = env.action_masks()
                    invalid = int(np.flatnonzero(~mask)[0])
                    before = env.game.snapshot(), tuple(env.game.actions)
                    returned, reward, terminated, truncated, invalid_info = env.step(
                        invalid
                    )
                    if (
                        env.game.snapshot() != before[0]
                        or tuple(env.game.actions) != before[1]
                        or not np.array_equal(returned, observation)
                        or reward != -1.0
                        or terminated
                        or truncated
                        or not invalid_info["invalid_action"]
                    ):
                        raise RuntimeError("invalid action changed environment state")
                    invalid_state_checks += 1
                discounted_task = 0.0
                discounted_shaping = 0.0
                final_info = None
                for step, raw in enumerate(witnesses[layout.layout_id]["actions"]):
                    action_id = encode_action(decode_replay_action(raw))
                    mask = env.action_masks()
                    if not mask[action_id]:
                        raise RuntimeError(
                            "reference witness requested a masked action"
                        )
                    observation, _, terminated, truncated, final_info = env.step(
                        action_id
                    )
                    if truncated or final_info["invalid_action"]:
                        raise RuntimeError(
                            "reference witness produced an invalid transition"
                        )
                    discounted_task += 0.99**step * final_info["task_reward"]
                    discounted_shaping += 0.99**step * final_info["shaping_reward"]
                    actions[action_kind(action_id)] += 1
                if final_info is None or not terminated or not final_info["is_success"]:
                    raise RuntimeError("reference witness did not capture the city")
                maximum_task_error = max(
                    maximum_task_error,
                    abs(discounted_task - final_info["outcome_score"]),
                )
                maximum_shaping_error = max(
                    maximum_shaping_error, abs(discounted_shaping)
                )
                profiles[layout.profile] += 1
        finally:
            env.close()
    if maximum_task_error > 1e-9 or maximum_shaping_error > 1e-9:
        raise RuntimeError("reward identities failed the accepted witness audit")
    return {
        "suite_digest": terrain.digest,
        "placement_suite_digest": placement.digest,
        "layouts_verified": len(terrain.layouts),
        "profiles": {profile: profiles[profile] for profile in PROFILES},
        "legal_witness_actions": sum(actions.values()),
        "action_kinds": dict(sorted(actions.items())),
        "invalid_state_checks": invalid_state_checks,
        "maximum_discounted_task_error": maximum_task_error,
        "maximum_discounted_shaping_error": maximum_shaping_error,
    }


def audit_checkpoint(initial_path: str | Path, latest_path: str | Path) -> dict:
    """Require a finite, genuinely updated 193-input masked PPO policy."""
    initial = MaskablePPO.load(initial_path, device="cpu")
    latest = MaskablePPO.load(latest_path, device="cpu")
    before = list(initial.policy.parameters())
    after = list(latest.policy.parameters())
    if len(before) != len(after):
        raise RuntimeError("checkpoint parameter structures differ")
    finite = all(torch.isfinite(value).all().item() for value in after)
    changed = sum(not torch.equal(a, b) for a, b in zip(before, after, strict=True))
    if not finite or changed == 0:
        raise RuntimeError("checkpoint is nonfinite or unchanged")
    if latest.observation_space.shape != (193,) or latest.action_space.n != 115:
        raise RuntimeError("checkpoint spaces differ from Step 2 contracts")
    return {
        "finite_parameters": finite,
        "parameter_tensors": len(after),
        "changed_parameter_tensors": changed,
        "observation_shape": list(latest.observation_space.shape),
        "action_count": int(latest.action_space.n),
        "num_timesteps": int(latest.num_timesteps),
        "optimizer_updates": int(latest._n_updates),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit Step 2 preflight contracts")
    parser.add_argument("--placement-suite", type=Path, required=True)
    parser.add_argument("--terrain-suite", type=Path, required=True)
    parser.add_argument("--witnesses", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--latest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = {
            "contract_audit": audit_contracts(
                args.placement_suite, args.terrain_suite, args.witnesses
            ),
            "checkpoint_audit": audit_checkpoint(args.initial, args.latest),
        }
        if not math.isfinite(result["contract_audit"]["maximum_discounted_task_error"]):
            raise RuntimeError("audit result is nonfinite")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        parser.exit(2, f"Step 2 preflight error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
