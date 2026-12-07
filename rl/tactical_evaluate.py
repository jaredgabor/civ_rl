"""Evaluate held-out tactical drills without exposing them to training."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO

from engine.actions import EndTurn, MeleeAttack
from engine.scripted_defender import DefenderPolicy
from engine.types import Outcome, Owner, TargetKind
from replay.codec import encode_action
from rl.baselines import (
    ModelPolicy,
    cpu_threads,
    policy_uses_mps,
    preserve_random_state,
    seed_sampling,
)
from rl.config import EVALUATION_ACTION_LIMIT, AgentConfig
from rl.model import ENTITY_ATTENTION_SCORER
from rl.tactical_scenarios import TacticalEnv, TacticalSuite


def load_entity_checkpoint(
    checkpoint: str | Path, *, device: str = "cpu"
) -> ModelPolicy:
    """Load a D08-style checkpoint with its saved policy interface."""
    path = Path(checkpoint)
    manifest = json.loads((path.parent.parent / "manifest.json").read_text())
    config = AgentConfig.from_dict(manifest["config"])
    model = MaskablePPO.load(path, device=device)
    return ModelPolicy(
        model,
        label=f"entity-seed-{manifest['seed']}",
        config=config,
        model_family=ENTITY_ATTENTION_SCORER,
        checkpoint_identity=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def evaluate_tactical(
    policy: ModelPolicy,
    suite: TacticalSuite,
    *,
    split: str = "validation",
    tactic: str | None = None,
    defender_policy_override: DefenderPolicy | None = None,
) -> dict:
    """Score a held-out tactical split in both policy sampling modes."""
    if policy.model_family != ENTITY_ATTENTION_SCORER:
        raise ValueError("tactical diagnostics require the entity-attention policy")
    if split not in ("validation", "test"):
        raise ValueError("tactical evaluation requires validation or test split")
    cases = tuple(
        case
        for case in suite.for_split(split)
        if tactic is None or case.tactic == tactic
    )
    env = TacticalEnv(
        suite,
        split=split,
        tactic=tactic,
        defender_policy_override=defender_policy_override,
        config=policy.config,
    )
    rows = []
    try:
        with (
            preserve_random_state(include_mps=policy_uses_mps(policy)),
            cpu_threads(policy.config.torch_threads),
        ):
            for index, case in enumerate(cases):
                for deterministic in (True, False):
                    sampling_seed = (
                        suite.generator_seed
                        + 100_000
                        + 2 * index
                        + int(not deterministic)
                    )
                    seed_sampling(sampling_seed)
                    rng = np.random.default_rng(sampling_seed)
                    observation, _ = env.reset(options={"case_id": case.case_id})
                    first_action = None
                    city_attacks = 0
                    unit_attacks = 0
                    end_turns = 0
                    for step in range(EVALUATION_ACTION_LIMIT):
                        mask = env.action_masks()
                        selected = int(
                            policy.choose(
                                {
                                    key: value.copy()
                                    for key, value in observation.items()
                                },
                                mask.copy(),
                                step=step,
                                deterministic=deterministic,
                                rng=rng,
                            )
                        )
                        if not 0 <= selected < len(mask) or not mask[selected]:
                            raise RuntimeError(
                                "policy selected an illegal tactical action"
                            )
                        action = env.candidate_snapshot.actions[selected]
                        if first_action is None:
                            first_action = encode_action(action)
                        if isinstance(action, MeleeAttack):
                            city_attacks += action.target_kind == TargetKind.CITY
                            unit_attacks += action.target_kind == TargetKind.UNIT
                        elif isinstance(action, EndTurn):
                            end_turns += 1
                        observation, _, terminated, truncated, info = env.step(selected)
                        if truncated or info["invalid_action"]:
                            raise RuntimeError(
                                "tactical evaluation made an invalid step"
                            )
                        if terminated:
                            break
                    else:
                        raise RuntimeError("tactical evaluation exceeded action limit")
                    rows.append(
                        {
                            "case_id": case.case_id,
                            "tactic": case.tactic,
                            "deterministic": deterministic,
                            "sampling_seed": sampling_seed,
                            "outcome": info["outcome"],
                            "captured": info["outcome"] == Outcome.CITY_CAPTURED.value,
                            "turn": info["turn"],
                            "action_count": info["attacker_decision_count"],
                            "city_hp": info["city_hp"],
                            "alive_attackers": info["alive_attackers"],
                            "alive_defenders": info["alive_defenders"],
                            "attacker_losses": sum(
                                unit.owner == Owner.ATTACKER for unit in case.spec.units
                            )
                            - info["alive_attackers"],
                            "city_attacks": city_attacks,
                            "unit_attacks": unit_attacks,
                            "end_turns": end_turns,
                            "immediate_capture": (
                                info["outcome"] == Outcome.CITY_CAPTURED.value
                                and info["attacker_decision_count"] == 1
                            ),
                            "healed_first": case.tactic == "heal"
                            and first_action == encode_action(EndTurn(Owner.ATTACKER)),
                            "first_action": first_action,
                        }
                    )
    finally:
        env.close()
    summary = {}
    for tactic_name in sorted({case.tactic for case in cases}):
        summary[tactic_name] = {
            mode: {
                "captures": sum(
                    row["captured"]
                    for row in rows
                    if row["tactic"] == tactic_name
                    and row["deterministic"] == deterministic
                ),
                "cases": sum(
                    row["tactic"] == tactic_name
                    and row["deterministic"] == deterministic
                    for row in rows
                ),
            }
            for mode, deterministic in (("deterministic", True), ("stochastic", False))
        }
    report = {
        "version": 1,
        "split": split,
        "tactic_filter": tactic,
        "suite_digest": suite.digest,
        "checkpoint_sha256": policy.checkpoint_identity,
        "summary": summary,
        "episodes": rows,
    }
    if defender_policy_override is not None:
        report["defender_policy_override"] = defender_policy_override.value
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument(
        "--tactic",
        choices=("finish", "heal", "concentrate_city", "concentrate_defender"),
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    suite = TacticalSuite.load(args.suite)
    policy = load_entity_checkpoint(args.checkpoint, device=args.device)
    report = evaluate_tactical(policy, suite, split=args.split, tactic=args.tactic)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
