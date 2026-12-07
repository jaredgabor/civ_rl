"""Build and verify attacker demonstrations for the tactical training split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from engine.scripted_defender import DefenderPolicy
from engine.types import Outcome
from replay.codec import canonical_json, decode_action, encode_action
from rl.tactical_scenarios import TacticalEnv, TacticalSuite, _witness

WITNESS_VERSION = 1
DEFENDER_POLICIES = (
    DefenderPolicy.AGGRESSIVE,
    DefenderPolicy.HEAL_UNTIL_FULL,
)


def _digest(payload: dict) -> str:
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def _verify_episode(suite: TacticalSuite, case_id: str, actions: tuple, policy) -> str:
    env = TacticalEnv(
        suite,
        split="train",
        allow_fixed_train_case=True,
        defender_policy_override=policy,
    )
    try:
        env.reset(options={"case_id": case_id})
        for action_index, action in enumerate(actions):
            candidates = env.candidate_snapshot.actions
            if action not in candidates:
                raise ValueError(f"witness action is illegal in {case_id}: {action}")
            _, _, terminated, truncated, info = env.step(candidates.index(action))
            if truncated or info["invalid_action"]:
                raise ValueError(f"witness step failed in {case_id}")
            if terminated and action_index != len(actions) - 1:
                raise ValueError(f"witness continued after termination in {case_id}")
        if env.game.state.outcome != Outcome.CITY_CAPTURED:
            raise ValueError(f"witness did not capture city in {case_id}")
        from replay.record import record_game

        return record_game(env.game).digest
    finally:
        env.close()


def build_witnesses(suite: TacticalSuite) -> dict:
    """Verify every training case and both defender choices where applicable."""
    cases = []
    for case in suite.for_split("train"):
        actions, digest = _witness(case.spec, case.tactic, case.engine_seed)
        policies = (
            DEFENDER_POLICIES if case.tactic == "concentrate_defender" else (None,)
        )
        verified = {
            "default" if policy is None else policy.value: _verify_episode(
                suite, case.case_id, actions, policy
            )
            for policy in policies
        }
        if any(value != digest for value in verified.values()):
            raise ValueError(f"engine and environment replays differ: {case.case_id}")
        cases.append(
            {
                "case_id": case.case_id,
                "tactic": case.tactic,
                "engine_seed": case.engine_seed,
                "actions": [encode_action(action) for action in actions],
                "replay_digest": digest,
                "verified_policies": sorted(verified),
            }
        )
    payload = {
        "version": WITNESS_VERSION,
        "suite_digest": suite.digest,
        "split": "train",
        "cases": cases,
    }
    return {**payload, "digest": _digest(payload)}


def load_witnesses(path: str | Path, suite: TacticalSuite) -> tuple[dict, ...]:
    data = json.loads(Path(path).read_text())
    if set(data) != {"version", "suite_digest", "split", "cases", "digest"}:
        raise ValueError("invalid tactical witness fields")
    payload = {key: value for key, value in data.items() if key != "digest"}
    if (
        data["version"] != WITNESS_VERSION
        or data["suite_digest"] != suite.digest
        or data["split"] != "train"
        or data["digest"] != _digest(payload)
    ):
        raise ValueError("tactical witnesses differ from the training suite")
    if {row["case_id"] for row in data["cases"]} != {
        case.case_id for case in suite.for_split("train")
    } or len(data["cases"]) != len(suite.for_split("train")):
        raise ValueError("tactical witness coverage differs from training cases")
    for row in data["cases"]:
        case = suite.find(row["case_id"], "train")
        actions = tuple(decode_action(action) for action in row["actions"])
        if (
            row["tactic"] != case.tactic
            or row["engine_seed"] != case.engine_seed
            or not actions
        ):
            raise ValueError("tactical witness metadata differs from case")
        if case.tactic == "concentrate_defender" and set(row["verified_policies"]) != {
            policy.value for policy in DEFENDER_POLICIES
        }:
            raise ValueError("concentrate-defender witness lacks policy verification")
    return tuple(data["cases"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    suite = TacticalSuite.load(args.suite)
    result = build_witnesses(suite)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        f"Verified {len(result['cases'])} training witnesses; digest {result['digest']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
