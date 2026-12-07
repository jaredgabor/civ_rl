"""Decision-focused tactical imitation; never starts PPO automatically."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO

from engine.actions import EndTurn, MeleeAttack
from engine.types import Owner, TargetKind
from rl.baselines import (
    ModelPolicy,
    cpu_threads,
    policy_uses_mps,
    preserve_random_state,
    seed_sampling,
)
from rl.config import AgentConfig, validate_seed
from rl.device import DEVICE_CHOICES, check_finite_training_state, resolve_device
from rl.entity_env import entity_contract_versions
from rl.model import ENTITY_ATTENTION_SCORER
from rl.rewards import reward_parameters
from rl.tactical_defender_train import (
    DEFAULT_WARMUP_LR,
    PRIOR_TACTICS,
    _counts,
    _reports,
    _source,
    preflight,
)
from rl.tactical_imitation import (
    DECISION_WEIGHTS,
    POST_KILL_WEIGHTS,
    decision_rows,
    decision_warmup,
    post_kill_rows,
)
from rl.tactical_scenarios import TacticalEnv, TacticalSuite

STAGE = "tactical-decision-warmup"
POST_KILL_STAGE = "tactical-postkill-warmup"
VERSION = 1
DEFAULT_UPDATES = 1024
DEFAULT_EVAL_EVERY = 64
DEFAULT_BATCH_SIZE = 64


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def _post_kill_source(
    checkpoint: Path, suite: TacticalSuite, witnesses_path: Path, seed: int
) -> tuple[AgentConfig, dict]:
    manifest = json.loads((checkpoint.parent.parent / "manifest.json").read_text())
    if (
        checkpoint.name != "selected.zip"
        or manifest.get("stage") != STAGE
        or manifest.get("status") not in ("needs_review", "ready_for_ppo_probe")
        or manifest.get("seed") != seed
        or manifest.get("suite_digest") != suite.digest
        or manifest.get("witness_digest")
        != json.loads(witnesses_path.read_text())["digest"]
        or manifest.get("selected_checkpoint_sha256") != _sha(checkpoint)
    ):
        raise ValueError(
            "post-kill continuation needs this seed's selected decision warm-up"
        )
    config = AgentConfig.from_dict(manifest["config"])
    if (
        manifest.get("reward_parameters") != reward_parameters(config)
        or manifest.get("contract_versions") != entity_contract_versions()
    ):
        raise ValueError("parent warm-up contract differs")
    return config, manifest


def _attack_options(env: TacticalEnv) -> tuple[MeleeAttack, ...]:
    state = env.game.state
    defenders = [
        unit_id
        for unit_id in state.units.live_ids()
        if state.units.view(unit_id).owner == Owner.DEFENDER
    ]
    if len(defenders) != 1:
        raise ValueError("decision diagnostic requires one living defender")
    target = defenders[0]
    return tuple(
        action
        for action in env.candidate_snapshot.actions
        if isinstance(action, MeleeAttack)
        and action.target_kind == TargetKind.UNIT
        and action.target_id == target
    )


def _choose(
    policy: ModelPolicy, observation: dict, env: TacticalEnv, *, deterministic: bool
) -> object:
    rng = np.random.default_rng(1)
    index = int(
        policy.choose(
            {key: value.copy() for key, value in observation.items()},
            env.action_masks().copy(),
            step=0,
            deterministic=deterministic,
            rng=rng,
        )
    )
    return env.candidate_snapshot.actions[index]


def decision_diagnostics(model, suite: TacticalSuite, config, identity: str) -> dict:
    """Held-out first hit and both teacher-forced second-hit branches."""
    policy = ModelPolicy(
        model,
        label="tactical-decision-warmup",
        config=config,
        model_family=ENTITY_ATTENTION_SCORER,
        checkpoint_identity=identity,
    )
    cases = tuple(
        case
        for case in suite.for_split("validation")
        if case.tactic == "concentrate_defender"
    )
    env = TacticalEnv(
        suite, split="validation", tactic="concentrate_defender", config=config
    )
    metrics = {
        mode: {
            "opening": 0,
            "opening_cases": len(cases),
            "follow_up": 0,
            "follow_up_cases": 0,
        }
        for mode in ("deterministic", "stochastic")
    }
    try:
        with (
            preserve_random_state(include_mps=policy_uses_mps(policy)),
            cpu_threads(config.torch_threads),
        ):
            for case_index, case in enumerate(cases):
                for mode, deterministic in (
                    ("deterministic", True),
                    ("stochastic", False),
                ):
                    seed_sampling(
                        suite.generator_seed
                        + 300_000
                        + case_index * 2
                        + int(not deterministic)
                    )
                    observation, _ = env.reset(options={"case_id": case.case_id})
                    options = _attack_options(env)
                    if len(options) != 2:
                        raise ValueError(
                            f"expected two opening defender attacks: {case.case_id}"
                        )
                    metrics[mode]["opening"] += (
                        _choose(policy, observation, env, deterministic=deterministic)
                        in options
                    )
                    for branch, first in enumerate(options):
                        seed_sampling(
                            suite.generator_seed
                            + 400_000
                            + case_index * 4
                            + branch * 2
                            + int(not deterministic)
                        )
                        observation, _, terminated, truncated, info = env.step(
                            env.candidate_snapshot.actions.index(first)
                        )
                        if terminated or truncated or info["invalid_action"]:
                            raise ValueError(
                                f"teacher first hit failed: {case.case_id}"
                            )
                        second_options = _attack_options(env)
                        if len(second_options) != 1:
                            raise ValueError(
                                f"expected one follow-up attack: {case.case_id}"
                            )
                        metrics[mode]["follow_up"] += (
                            _choose(
                                policy, observation, env, deterministic=deterministic
                            )
                            == second_options[0]
                        )
                        metrics[mode]["follow_up_cases"] += 1
                        env.reset(options={"case_id": case.case_id})
    finally:
        env.close()
    return metrics


def post_kill_diagnostics(model, suite: TacticalSuite, config, identity: str) -> dict:
    """Test held-out recovery-to-assault decisions from teacher-forced states."""
    policy = ModelPolicy(
        model,
        label="tactical-postkill-warmup",
        config=config,
        model_family=ENTITY_ATTENTION_SCORER,
        checkpoint_identity=identity,
    )
    cases = tuple(
        case
        for case in suite.for_split("validation")
        if case.tactic == "concentrate_defender"
    )
    env = TacticalEnv(
        suite, split="validation", tactic="concentrate_defender", config=config
    )
    metrics = {
        mode: {
            "recover": 0,
            "ready_attack": 0,
            "second_city_attack": 0,
            "cases": len(cases),
        }
        for mode in ("deterministic", "stochastic")
    }

    def step(action: object) -> dict:
        candidates = env.candidate_snapshot.actions
        if action not in candidates:
            raise ValueError("teacher action is not legal in post-kill diagnostic")
        observation, _, terminated, truncated, info = env.step(candidates.index(action))
        if terminated or truncated or info["invalid_action"]:
            raise ValueError("post-kill teacher state ended unexpectedly")
        return observation

    def city_attacks() -> tuple[MeleeAttack, ...]:
        return tuple(
            action
            for action in env.candidate_snapshot.actions
            if isinstance(action, MeleeAttack) and action.target_kind == TargetKind.CITY
        )

    try:
        with (
            preserve_random_state(include_mps=policy_uses_mps(policy)),
            cpu_threads(config.torch_threads),
        ):
            for case_index, case in enumerate(cases):
                for mode, deterministic in (
                    ("deterministic", True),
                    ("stochastic", False),
                ):
                    seed_sampling(
                        suite.generator_seed
                        + 500_000
                        + case_index * 2
                        + int(not deterministic)
                    )
                    env.reset(options={"case_id": case.case_id})
                    first_options = _attack_options(env)
                    if len(first_options) != 2:
                        raise ValueError(
                            "post-kill diagnostic needs two opening attacks"
                        )
                    step(first_options[0])
                    second_options = _attack_options(env)
                    if len(second_options) != 1:
                        raise ValueError("post-kill diagnostic needs one second hit")
                    observation = step(second_options[0])
                    end_turn = EndTurn(Owner.ATTACKER)
                    metrics[mode]["recover"] += (
                        _choose(policy, observation, env, deterministic=deterministic)
                        == end_turn
                    )
                    for _ in range(case.spec.turn_limit):
                        if all(
                            env.game.state.units.view(unit_id).hp == 100
                            for unit_id in (0, 1)
                        ):
                            break
                        observation = step(end_turn)
                    else:
                        raise ValueError("post-kill teacher did not reach full health")
                    first_city = city_attacks()
                    if len(first_city) != 2:
                        raise ValueError("post-kill diagnostic needs two city attacks")
                    metrics[mode]["ready_attack"] += (
                        _choose(policy, observation, env, deterministic=deterministic)
                        in first_city
                    )
                    observation = step(first_city[0])
                    second_city = city_attacks()
                    if len(second_city) != 1:
                        raise ValueError(
                            "post-kill diagnostic needs the other city attack"
                        )
                    metrics[mode]["second_city_attack"] += (
                        _choose(policy, observation, env, deterministic=deterministic)
                        == second_city[0]
                    )
    finally:
        env.close()
    return metrics


def _gate(counts: dict, decisions: dict) -> bool:
    return (
        decisions["deterministic"]["opening"] >= 19
        and decisions["deterministic"]["follow_up"] >= 38
        and all(
            counts[name][mode] >= 19
            for name in PRIOR_TACTICS
            for mode in ("deterministic", "stochastic")
        )
        and all(
            counts[f"concentrate_defender:{script}"][mode] >= 15
            for script in ("aggressive", "heal_until_full")
            for mode in ("deterministic", "stochastic")
        )
    )


def _score(counts: dict, decisions: dict) -> tuple[int, ...]:
    defender = [
        counts[f"concentrate_defender:{script}"][mode]
        for script in ("aggressive", "heal_until_full")
        for mode in ("deterministic", "stochastic")
    ]
    prior = [
        counts[name][mode]
        for name in PRIOR_TACTICS
        for mode in ("deterministic", "stochastic")
    ]
    return (
        int(_gate(counts, decisions)),
        min(defender),
        min(prior),
        decisions["deterministic"]["opening"],
        decisions["deterministic"]["follow_up"],
        sum(defender) + sum(prior),
    )


def _post_kill_gate(counts: dict, decisions: dict, continuation: dict) -> bool:
    return _gate(counts, decisions) and all(
        continuation["deterministic"][name] >= 19
        for name in ("recover", "ready_attack", "second_city_attack")
    )


def _post_kill_score(
    counts: dict, decisions: dict, continuation: dict
) -> tuple[int, ...]:
    defender = [
        counts[f"concentrate_defender:{script}"][mode]
        for script in ("aggressive", "heal_until_full")
        for mode in ("deterministic", "stochastic")
    ]
    prior = [
        counts[name][mode]
        for name in PRIOR_TACTICS
        for mode in ("deterministic", "stochastic")
    ]
    return (
        int(_post_kill_gate(counts, decisions, continuation)),
        min(defender),
        min(prior),
        continuation["deterministic"]["ready_attack"],
        continuation["deterministic"]["second_city_attack"],
        continuation["deterministic"]["recover"],
        decisions["deterministic"]["opening"],
        decisions["deterministic"]["follow_up"],
        sum(defender) + sum(prior),
    )


def train(
    *,
    seed: int,
    checkpoint: Path,
    suite_path: Path,
    witnesses_path: Path,
    output: Path,
    device: str = "cpu",
    updates: int = DEFAULT_UPDATES,
    eval_every: int = DEFAULT_EVAL_EVERY,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_WARMUP_LR,
    phase: str = "decision",
) -> dict:
    """Run bounded imitation, save each validation, stop after two gated checks."""
    validate_seed(seed)
    if (
        phase not in ("decision", "postkill")
        or type(updates) is not int
        or updates < 1
        or type(eval_every) is not int
        or eval_every < 1
        or type(batch_size) is not int
        or batch_size < 1
        or not 0 < learning_rate <= 1
    ):
        raise ValueError("invalid decision warm-up settings")
    if output.exists():
        raise FileExistsError(output)
    device = resolve_device(device)
    suite = TacticalSuite.load(suite_path)
    if phase == "decision":
        source = preflight(
            seed=seed,
            checkpoint=checkpoint,
            suite_path=suite_path,
            witnesses_path=witnesses_path,
        )
        config = _source(checkpoint, suite, seed)
        rows = decision_rows(suite, witnesses_path, config)
        mixture = DECISION_WEIGHTS
    else:
        config, source = _post_kill_source(checkpoint, suite, witnesses_path, seed)
        rows = post_kill_rows(suite, witnesses_path, config)
        mixture = POST_KILL_WEIGHTS
    output.mkdir(parents=True)
    (output / "checkpoints").mkdir()
    (output / "validation").mkdir()
    manifest = {
        "version": VERSION,
        "stage": STAGE if phase == "decision" else POST_KILL_STAGE,
        "phase": phase,
        "status": "running",
        "seed": seed,
        "source_checkpoint": str(checkpoint.resolve()),
        "source_checkpoint_sha256": _sha(checkpoint),
        "suite_path": str(suite_path.resolve()),
        "suite_digest": suite.digest,
        "witness_path": str(witnesses_path.resolve()),
        "witness_digest": json.loads(witnesses_path.read_text())["digest"],
        "device": device,
        "config": config.to_dict(),
        "reward_parameters": reward_parameters(config),
        "contract_versions": entity_contract_versions(),
        "updates_cap": updates,
        "eval_every": eval_every,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "mixture": mixture,
        "decision_rows": {name: len(examples) for name, examples in rows.items()},
        "defender_healing_probability": source["defender_healing_probability"],
        "history": [],
    }
    _write(output / "manifest.json", manifest)
    model = MaskablePPO.load(checkpoint, device=device, seed=seed)
    # Imitation uses a separate optimizer; PPO should resume with fresh moments.
    model.policy.optimizer.state.clear()
    best_score: tuple[int, ...] | None = None
    gate_streak = 0

    def evaluate(update: int, loss: float | None) -> bool:
        nonlocal best_score, gate_streak
        check_finite_training_state(model)
        latest = output / "checkpoints" / "latest.zip"
        model.save(latest)
        identity = _sha(latest)
        reports = _reports(model, suite, config, identity)
        counts = _counts(reports)
        decisions = decision_diagnostics(model, suite, config, identity)
        continuation = (
            post_kill_diagnostics(model, suite, config, identity)
            if phase == "postkill"
            else None
        )
        passed = (
            _post_kill_gate(counts, decisions, continuation)
            if continuation is not None
            else _gate(counts, decisions)
        )
        gate_streak = gate_streak + 1 if passed and update > 0 else 0
        score = (
            _post_kill_score(counts, decisions, continuation)
            if continuation is not None
            else _score(counts, decisions)
        )
        selected = best_score is None or score > best_score
        if selected:
            shutil.copy2(latest, output / "checkpoints" / "selected.zip")
            best_score = score
            manifest["selected_checkpoint_sha256"] = identity
        report = {
            "update": update,
            "loss": loss,
            "checkpoint_sha256": identity,
            "counts": counts,
            "decisions": decisions,
            "continuation": continuation,
            "gate_passed": passed,
            "gate_streak": gate_streak,
            "selected": selected,
            "score": list(score),
            "reports": reports,
        }
        path = output / "validation" / f"update-{update:04d}.json"
        _write(path, report)
        manifest["history"].append(
            {
                "update": update,
                "report": str(path),
                "counts": counts,
                "decisions": decisions,
                "continuation": continuation,
                "gate_passed": passed,
            }
        )
        manifest["latest_update"] = update
        manifest["latest_checkpoint_sha256"] = identity
        manifest["selected_score"] = list(best_score)
        manifest["gate_streak"] = gate_streak
        _write(output / "manifest.json", manifest)
        print(
            json.dumps(
                {
                    "update": update,
                    "counts": counts,
                    "decisions": decisions,
                    "continuation": continuation,
                    "gate_streak": gate_streak,
                }
            ),
            flush=True,
        )
        return gate_streak >= 2

    with cpu_threads(config.torch_threads):
        evaluate(0, None)
        history = decision_warmup(
            model,
            rows,
            updates=updates,
            eval_every=eval_every,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed,
            max_grad_norm=config.max_grad_norm,
            on_evaluate=evaluate,
            weights=mixture,
        )
    manifest["loss_history"] = history
    manifest["status"] = "ready_for_ppo_probe" if gate_streak >= 2 else "needs_review"
    manifest["completion_reason"] = (
        "two_consecutive_gates" if gate_streak >= 2 else "update_cap_without_gate"
    )
    _write(output / "manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--witnesses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="cpu")
    parser.add_argument("--updates", type=int, default=DEFAULT_UPDATES)
    parser.add_argument("--eval-every", type=int, default=DEFAULT_EVAL_EVERY)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_WARMUP_LR)
    parser.add_argument("--phase", choices=("decision", "postkill"), default="decision")
    args = parser.parse_args(argv)
    result = train(
        seed=args.seed,
        checkpoint=args.checkpoint,
        suite_path=args.suite,
        witnesses_path=args.witnesses,
        output=args.output,
        device=args.device,
        updates=args.updates,
        eval_every=args.eval_every,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        phase=args.phase,
    )
    print(
        json.dumps(
            {"status": result["status"], "latest_update": result["latest_update"]}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
