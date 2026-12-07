"""Masked baseline evaluation, seed banks, selection metrics, and replay export."""

import argparse
import hashlib
import json
import math
import platform
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from debug.formatting import format_action, format_event, format_snapshot
from engine.actions import EndTurn, MeleeAttack, Move, RangedAttack
from engine.game import Game
from engine.traces import INITIAL_VICTORY_TRACE
from engine.types import Outcome
from replay.codec import encode_action as encode_typed_action
from replay.record import ReplayPlayer, ReplayRecord, record_game
from rl.actions import decode_action, normalize_action_id
from rl.baselines import (
    ModelPolicy,
    Policy,
    RandomLegalPolicy,
    ScriptedPolicy,
    UntrainedPolicy,
    cpu_threads,
    policy_uses_mps,
    preserve_random_state,
    seed_sampling,
)
from rl.candidate_env import CandidateCivSiegeEnv
from rl.candidates import DEFAULT_CANDIDATE_CAPACITY, audit_candidate_steps
from rl.config import (
    EVALUATION_ACTION_LIMIT,
    REWARD_PRESETS,
    AgentConfig,
    validate_seed,
)
from rl.entity_observation import audit_entity_candidate_steps
from rl.experiment import ExperimentBudget
from rl.model import (
    CANDIDATE_SCORER,
    LEGACY_MLP,
    MODEL_FAMILIES,
    is_candidate_model_family,
    make_environment,
    model_contract_versions,
)
from rl.provenance import package_version
from rl.rewards import reward_parameters

SEED_BANKS = {
    "smoke": tuple(range(30_000, 30_005)),
    "validation": tuple(range(10_000, 10_050)),
    "final": tuple(range(20_000, 20_200)),
}
SEED_BANK_VERSION = 1


@dataclass(frozen=True, slots=True)
class EpisodeMetrics:
    sampling_seed: int
    engine_seed: int
    outcome: str
    turn: int
    action_count: int
    task_return: float
    shaping_return: float
    total_return: float
    discounted_task_return: float
    discounted_shaping_return: float
    alive_attackers: int
    unit_hp: tuple[int, ...]
    city_hp: int
    zero_hp_uncaptured: bool
    reached_zero_hp_uncaptured: bool
    action_sequence_sha256: str
    discounted_total_return: float
    outcome_score: float
    reward_compensation: float
    action_counts: dict[str, int]


def action_kind(action_id: int) -> str:
    return typed_action_kind(decode_action(action_id))


def typed_action_kind(action) -> str:
    return {
        Move: "move",
        MeleeAttack: "melee",
        RangedAttack: "ranged",
        EndTurn: "end_turn",
    }[type(action)]


def wilson_interval(successes: int, episodes: int) -> tuple[float, float]:
    if (
        type(episodes) is not int
        or episodes <= 0
        or type(successes) is not int
        or not 0 <= successes <= episodes
    ):
        raise ValueError(
            "Wilson counts require 0 <= successes <= episodes and episodes > 0"
        )
    z = 1.959963984540054
    fraction = successes / episodes
    denominator = 1 + z * z / episodes
    center = (fraction + z * z / (2 * episodes)) / denominator
    radius = (
        z
        * math.sqrt(fraction * (1 - fraction) / episodes + z * z / (4 * episodes**2))
        / denominator
    )
    return (
        0.0 if successes == 0 else max(0.0, center - radius),
        1.0 if successes == episodes else min(1.0, center + radius),
    )


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    policy: str
    deterministic: bool
    config: AgentConfig
    episodes: tuple[EpisodeMetrics, ...]
    elapsed_seconds: float
    replays: dict[str, ReplayRecord]
    sidecars: dict[str, dict]
    model_family: str = LEGACY_MLP
    candidate_capacity: int = DEFAULT_CANDIDATE_CAPACITY

    @property
    def summary(self) -> dict:
        captures = [
            item
            for item in self.episodes
            if item.outcome == Outcome.CITY_CAPTURED.value
        ]
        timeouts = [
            item for item in self.episodes if item.outcome == Outcome.TURN_LIMIT.value
        ]
        count = len(self.episodes)
        return {
            "policy": self.policy,
            "mode": "deterministic" if self.deterministic else "stochastic",
            "episodes": count,
            "captures": len(captures),
            "capture_rate": len(captures) / count,
            "capture_rate_wilson95": None
            if self.deterministic
            else list(wilson_interval(len(captures), count)),
            "outcomes": dict(Counter(item.outcome for item in self.episodes)),
            "mean_capture_turn": None
            if not captures
            else float(np.mean([item.turn for item in captures])),
            "median_capture_turn": None
            if not captures
            else float(np.median([item.turn for item in captures])),
            "mean_capture_actions": None
            if not captures
            else float(np.mean([item.action_count for item in captures])),
            "median_capture_actions": None
            if not captures
            else float(np.median([item.action_count for item in captures])),
            "mean_timeout_city_hp": None
            if not timeouts
            else float(np.mean([item.city_hp for item in timeouts])),
            "timeout_with_damage_fraction": None
            if not timeouts
            else sum(item.city_hp < 100 for item in timeouts) / len(timeouts),
            "reached_zero_hp_uncaptured_count": sum(
                item.reached_zero_hp_uncaptured for item in self.episodes
            ),
            "action_counts": {
                kind: sum(item.action_counts[kind] for item in self.episodes)
                for kind in ("move", "melee", "ranged", "end_turn")
            },
            "mean_actions": float(
                np.mean([item.action_count for item in self.episodes])
            ),
            "mean_task_return": float(
                np.mean([item.task_return for item in self.episodes])
            ),
            "mean_shaping_return": float(
                np.mean([item.shaping_return for item in self.episodes])
            ),
            "mean_total_return": float(
                np.mean([item.total_return for item in self.episodes])
            ),
            "invalid_actions": 0,  # Invalid requests raise; never hide them in averages.
            "elapsed_seconds": self.elapsed_seconds,
            "actions_per_second": sum(item.action_count for item in self.episodes)
            / self.elapsed_seconds,
        }

    def to_dict(self) -> dict:
        return {
            "evaluation_version": 3
            if is_candidate_model_family(self.model_family)
            else 2,
            "contract_versions": model_contract_versions(self.model_family),
            "model_family": self.model_family,
            "candidate_capacity": self.candidate_capacity
            if is_candidate_model_family(self.model_family)
            else None,
            "seed_bank_version": SEED_BANK_VERSION,
            "config": self.config.to_dict(),
            "reward_parameters": reward_parameters(self.config),
            "summary": self.summary,
            "episodes": [asdict(item) for item in self.episodes],
            "representative_replays": {
                key: record.digest for key, record in self.replays.items()
            },
        }


def selection_score(
    deterministic: EvaluationReport, stochastic: EvaluationReport
) -> tuple:
    """Rank by deterministic win, then stochastic wins, then capture turns."""
    if (
        not deterministic.deterministic
        or len(deterministic.episodes) != 1
        or stochastic.deterministic
    ):
        raise ValueError(
            "selection requires one deterministic rollout and a stochastic bank"
        )
    if (
        deterministic.policy != stochastic.policy
        or deterministic.config != stochastic.config
    ):
        raise ValueError(
            "selection reports must describe the same policy and configuration"
        )
    det, sampled = deterministic.summary, stochastic.summary
    turns = sampled["mean_capture_turn"]
    return (
        det["captures"],
        sampled["capture_rate"],
        -math.inf if turns is None else -turns,
    )


def evaluate(
    policy: Policy,
    *,
    sampling_seeds: tuple[int, ...] = SEED_BANKS["validation"],
    deterministic: bool = False,
    config: AgentConfig = AgentConfig(),
    engine_seed: int = 0,
    model_family: str | None = None,
    candidate_capacity: int = DEFAULT_CANDIDATE_CAPACITY,
) -> EvaluationReport:
    """Evaluate on a private environment, restoring caller RNGs even on error."""
    validate_seed(engine_seed)
    if not sampling_seeds or len(set(sampling_seeds)) != len(sampling_seeds):
        raise ValueError("sampling seeds must be nonempty and unique")
    for seed in sampling_seeds:
        validate_seed(seed)
    if deterministic and len(sampling_seeds) != 1:
        raise ValueError("use one deterministic rollout on this fixed scenario")
    if isinstance(policy, (UntrainedPolicy, ModelPolicy)) and policy.config != config:
        raise ValueError("policy and evaluation config must match")
    policy_family = getattr(policy, "model_family", None)
    if model_family is None:
        model_family = policy_family or LEGACY_MLP
    if policy_family is not None and policy_family != model_family:
        raise ValueError("policy and evaluation model families must match")
    if policy_family is not None:
        candidate_capacity = policy.candidate_capacity
    model_contract_versions(model_family)
    episodes, replays, sidecars = [], {}, {}
    started = perf_counter()
    env = make_environment(
        model_family,
        config=config,
        candidate_capacity=candidate_capacity,
    )
    try:
        with (
            preserve_random_state(include_mps=policy_uses_mps(policy)),
            cpu_threads(config.torch_threads),
        ):
            for seed in sampling_seeds:
                seed_sampling(seed)
                rng = np.random.default_rng(seed)
                observation, _ = env.reset(seed=engine_seed)
                reference = (
                    Game(INITIAL_VICTORY_TRACE.scenario, seed=engine_seed)
                    if isinstance(policy, ScriptedPolicy)
                    else None
                )
                reward_steps = []
                action_counts = {
                    kind: 0 for kind in ("move", "melee", "ranged", "end_turn")
                }
                reached_zero_hp_uncaptured = False
                for step in range(EVALUATION_ACTION_LIMIT):
                    mask = env.action_masks()
                    if not mask.any():
                        raise RuntimeError("live evaluation state has no legal actions")
                    policy_observation = (
                        {key: value.copy() for key, value in observation.items()}
                        if isinstance(observation, dict)
                        else observation.copy()
                    )
                    selected = policy.choose(
                        policy_observation,
                        mask.copy(),
                        step=step,
                        deterministic=deterministic,
                        rng=rng,
                    )
                    action_index = (
                        int(selected)
                        if is_candidate_model_family(model_family)
                        else normalize_action_id(selected)
                    )
                    if not 0 <= action_index < len(mask) or not mask[action_index]:
                        raise RuntimeError(
                            f"{policy.label} requested masked action {action_index} at step {step}"
                        )
                    if isinstance(env, CandidateCivSiegeEnv):
                        decision = env.candidate_snapshot
                        typed_action = decision.actions[action_index]
                        decision_data = {
                            "candidate_index": action_index,
                            "typed_action_key": list(
                                decision.action_keys[action_index]
                            ),
                            "candidate_list_digest": decision.decision_digest,
                            "candidate_count": decision.candidate_count,
                            "candidate_episode_identity": decision.episode_identity,
                            "descriptor_version": decision.descriptor_version,
                        }
                    else:
                        typed_action = decode_action(action_index)
                        decision_data = {
                            "action_id": action_index,
                        }
                    observation, reward, terminated, truncated, info = env.step(
                        action_index
                    )
                    reached_zero_hp_uncaptured |= bool(
                        info["city_hp"] == 0 and info["city_active"]
                    )
                    if info["invalid_action"] or truncated:
                        raise RuntimeError(
                            "evaluation produced an invalid request or unexpected truncation"
                        )
                    if reference is not None:
                        expected_action = INITIAL_VICTORY_TRACE.actions[step]
                        expected_events = reference.apply(expected_action)
                        if (
                            env.game.actions[-1] != expected_action
                            or info["events"] != expected_events
                            or env.game.snapshot() != reference.snapshot()
                        ):
                            raise RuntimeError(
                                f"scripted wrapper/engine divergence at step {step}"
                            )
                    reward_steps.append(
                        {
                            "engine_action_index": step,
                            **decision_data,
                            "typed_action": encode_typed_action(typed_action),
                            "defender_phase_actions": [
                                encode_typed_action(action)
                                for action in info.get("defender_phase_actions", ())
                            ],
                            "defender_phase_damage_to_attackers": info.get(
                                "defender_phase_damage_to_attackers", 0
                            ),
                            "task_reward": info["task_reward"],
                            "shaping_reward": info["shaping_reward"],
                            "reward": reward,
                            "outcome_score": info["outcome_score"],
                            "reward_compensation": info["reward_compensation"],
                        }
                    )
                    action_counts[typed_action_kind(typed_action)] += 1
                    if terminated:
                        break
                else:
                    raise RuntimeError(
                        "evaluation did not terminate within "
                        f"{EVALUATION_ACTION_LIMIT} legal actions"
                    )
                snapshot = env.game.snapshot()
                city = snapshot.cities[0]
                task_return = sum(item["task_reward"] for item in reward_steps)
                shaping_return = sum(item["shaping_reward"] for item in reward_steps)
                discounted_task = sum(
                    config.gamma**i * item["task_reward"]
                    for i, item in enumerate(reward_steps)
                )
                discounted_shaping = sum(
                    config.gamma**i * item["shaping_reward"]
                    for i, item in enumerate(reward_steps)
                )
                episodes.append(
                    EpisodeMetrics(
                        seed,
                        engine_seed,
                        snapshot.outcome.value,
                        snapshot.turn,
                        len(reward_steps),
                        task_return,
                        shaping_return,
                        task_return + shaping_return,
                        discounted_task,
                        discounted_shaping,
                        sum(unit.alive for unit in snapshot.units),
                        tuple(unit.hp for unit in snapshot.units),
                        city.hp,
                        city.hp == 0 and city.active,
                        reached_zero_hp_uncaptured,
                        hashlib.sha256(
                            json.dumps(
                                [item["typed_action"] for item in reward_steps],
                                sort_keys=True,
                                separators=(",", ":"),
                            ).encode()
                        ).hexdigest(),
                        discounted_task + discounted_shaping,
                        info["outcome_score"],
                        info["reward_compensation"],
                        action_counts,
                    )
                )
                # Keep the first example of each outcome, not the most flattering one.
                if snapshot.outcome.value not in replays:
                    key = snapshot.outcome.value
                    record = record_game(env.game)
                    replays[key] = record
                    sidecars[key] = {
                        "sidecar_version": 3
                        if is_candidate_model_family(model_family)
                        else 2,
                        "replay_digest": record.digest,
                        "contract_versions": model_contract_versions(model_family),
                        "model_family": model_family,
                        "candidate_capacity": candidate_capacity
                        if is_candidate_model_family(model_family)
                        else None,
                        "checkpoint_sha256": getattr(
                            policy, "checkpoint_identity", None
                        ),
                        "config": config.to_dict(),
                        "reward_parameters": reward_parameters(config),
                        "policy": policy.label,
                        "sampling_seed": seed,
                        "engine_seed": engine_seed,
                        "deterministic": deterministic,
                        "steps": reward_steps,
                    }
    finally:
        env.close()
    return EvaluationReport(
        policy.label,
        deterministic,
        config,
        tuple(episodes),
        perf_counter() - started,
        replays,
        sidecars,
        model_family,
        candidate_capacity,
    )


def save_report(
    report: EvaluationReport, directory: str | Path, *, render: bool = False
) -> Path:
    """Create a new run directory; preserve any earlier experiment at that path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]

    def git_output(*args):
        result = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=False
        )
        return result.stdout.strip() if result.returncode == 0 else None

    data = report.to_dict()
    data["provenance"] = {
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_status": git_output("status", "--short"),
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
            )
        },
    }
    (directory / "report.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    for key, record in report.replays.items():
        if report.model_family == CANDIDATE_SCORER:
            audit_candidate_steps(record, report.sidecars[key]["steps"])
        elif is_candidate_model_family(report.model_family):
            audit_entity_candidate_steps(record, report.sidecars[key]["steps"])
        record.save(directory / f"{key}.json")
        (directory / f"{key}.rl.json").write_text(
            json.dumps(report.sidecars[key], indent=2, allow_nan=False) + "\n"
        )
        player = ReplayPlayer(record)
        lines = [format_snapshot(player.frame().snapshot)]
        renderer = None
        if render:
            from render.debug_renderer import DebugRenderer

            renderer = DebugRenderer()
            renderer.save_png(player.frame().snapshot, directory / f"{key}-opening.png")
        for _ in record.actions:
            frame = player.step()
            lines.append(f"Action {frame.index - 1}: {format_action(frame.action)}")
            lines.extend(format_event(event) for event in frame.events)
            lines.append(format_snapshot(frame.snapshot))
        (directory / f"{key}.txt").write_text("\n".join(lines) + "\n")
        if renderer is not None:
            frame = player.frame()
            renderer.save_png(
                frame.snapshot,
                directory / f"{key}-final.png",
                last_action=frame.action,
                events=frame.events,
            )
    return directory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a Civ-RL baseline or saved masked policy"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--baseline", choices=("scripted", "random", "untrained"))
    source.add_argument("--model", type=Path)
    parser.add_argument("--mode", choices=("deterministic", "stochastic"))
    parser.add_argument("--bank", choices=tuple(SEED_BANKS), default="validation")
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument("--model-family", choices=MODEL_FAMILIES, default=LEGACY_MLP)
    parser.add_argument(
        "--candidate-capacity", type=int, default=DEFAULT_CANDIDATE_CAPACITY
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--reward-preset", choices=REWARD_PRESETS)
    parser.add_argument("--experiment-root", type=Path)
    parser.add_argument("--experiment-max-actions", type=int, default=3_000_000)
    parser.add_argument("--experiment-max-seconds", type=float, default=7_200.0)
    args = parser.parse_args(argv)
    try:
        if args.render and args.output is None:
            raise ValueError("--render requires --output")
        if args.experiment_root is not None and args.output is None:
            raise ValueError("--experiment-root requires --output")
        budget = None
        if args.experiment_root is not None:
            budget = ExperimentBudget(
                args.experiment_root,
                max_actions=args.experiment_max_actions,
                max_seconds=args.experiment_max_seconds,
            )
            budget._name(args.output)
            if budget.summary()["remaining_seconds"] <= 0:
                raise ValueError("the shared experiment wall-time cap is exhausted")
        if args.model is not None and args.reward_preset is not None:
            raise ValueError("a saved model uses the reward preset in its manifest")
        if args.model is not None and args.model_family != LEGACY_MLP:
            raise ValueError("a saved model uses the family in its manifest")
        config = AgentConfig(reward_preset=args.reward_preset or "turn-damage-v2")
        if args.model is not None:
            policy = ModelPolicy.load(args.model)
            config = policy.config
        elif args.baseline == "scripted":
            policy = ScriptedPolicy()
        elif args.baseline == "random":
            policy = RandomLegalPolicy()
        else:
            policy = UntrainedPolicy(
                seed=args.model_seed,
                config=config,
                model_family=args.model_family,
                candidate_capacity=args.candidate_capacity,
            )
        mode = args.mode or (
            "deterministic" if args.baseline == "scripted" else "stochastic"
        )
        deterministic = mode == "deterministic"
        seeds = SEED_BANKS[args.bank][:1] if deterministic else SEED_BANKS[args.bank]
        started = perf_counter()
        report = evaluate(
            policy,
            sampling_seeds=seeds,
            deterministic=deterministic,
            config=config,
            model_family=getattr(policy, "model_family", args.model_family),
            candidate_capacity=getattr(
                policy, "candidate_capacity", args.candidate_capacity
            ),
        )
        if args.output is not None:
            save_report(report, args.output, render=args.render)
        if budget is not None:
            budget.charge_evaluation(
                args.output, elapsed_seconds=perf_counter() - started
            )
        print(json.dumps(report.summary, indent=2, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print(f"Evaluation error: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
