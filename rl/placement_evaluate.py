"""Explicit Step 1 case banks, placement evaluation, and checkpoint ranking."""

import argparse
import hashlib
import json
import math
import platform
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np

from engine.traces import INITIAL_VICTORY_TRACE
from engine.types import Outcome
from replay.codec import encode_action as encode_typed_action
from replay.record import ReplayRecord, record_game
from rl.actions import decode_action, encode_action, normalize_action_id
from rl.baselines import (
    ModelPolicy,
    Policy,
    RandomLegalPolicy,
    UntrainedPolicy,
    cpu_threads,
    policy_uses_mps,
    preserve_random_state,
    seed_sampling,
)
from rl.candidate_env import CandidateCivSiegeEnv
from rl.candidates import (
    DEFAULT_CANDIDATE_CAPACITY,
    action_key,
    audit_candidate_steps,
)
from rl.config import EVALUATION_ACTION_LIMIT, AgentConfig, validate_seed
from rl.entity_env import EntityCivSiegeEnv
from rl.entity_observation import audit_entity_candidate_steps
from rl.environment_spec import EnvironmentSpec, PlacementSuite, TerrainSuite
from rl.evaluate import typed_action_kind, wilson_interval
from rl.experiment import ExperimentBudget
from rl.model import (
    CANDIDATE_SCORER,
    LEGACY_MLP,
    MODEL_FAMILIES,
    is_candidate_model_family,
    make_environment,
    model_contract_versions,
)
from rl.placement_controller import verify_placement_win
from rl.provenance import package_version
from rl.rewards import reward_parameters
from rl.terrain_controller import verify_terrain_win
from rl.terrain_layouts import PROFILES, TerrainLayout

CASE_BANK_VERSION = 2
REPORT_VERSION = 6
SIDECAR_VERSION = 5
BANKS = {
    "placement_validation": ("validation", 2, 100_000),
    "placement_final": ("final", 5, 200_000),
    "canonical_validation": ("canonical", 50, 300_000),
    "canonical_final": ("canonical", 200, 400_000),
    "terrain_validation": ("validation", 2, 500_000),
    "terrain_final": ("final", 5, 600_000),
    "open_regression_validation": ("validation", 1, 700_000),
    "open_regression_final": ("final", 2, 800_000),
    "canonical_terrain_validation": ("canonical", 25, 900_000),
    "canonical_terrain_final": ("canonical", 100, 1_000_000),
}


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    case_id: str
    bank: str
    layout_id: str
    split: str
    engine_seed: int
    sampling_seed: int
    deterministic: bool

    def __post_init__(self) -> None:
        if self.bank not in BANKS or self.split != BANKS[self.bank][0]:
            raise ValueError("case bank/split mismatch")
        if not self.case_id or type(self.layout_id) is not str:
            raise ValueError("case needs stable identities")
        validate_seed(self.engine_seed)
        validate_seed(self.sampling_seed)
        if type(self.deterministic) is not bool:
            raise ValueError("deterministic flag must be boolean")


def _stable_open_subset(
    suite: PlacementSuite, split: str, count: int
) -> tuple[str, ...]:
    """Select a stable regression subset while spreading geometry tags."""
    rows = list(suite.for_split(split))
    if len(rows) < count:
        raise ValueError("placement suite is too small for the regression bank")
    selected = []
    direction = Counter()
    location = Counter()
    distance = Counter()
    while len(selected) < count:
        row = min(
            rows,
            key=lambda item: (
                distance[item.distance_stratum],
                direction[item.direction_sector],
                location[item.city_location],
                hashlib.sha256(item.layout_id.encode()).hexdigest(),
            ),
        )
        rows.remove(row)
        selected.append(row.layout_id)
        distance[row.distance_stratum] += 1
        direction[row.direction_sector] += 1
        location[row.city_location] += 1
    return tuple(selected)


def build_cases(
    suite: PlacementSuite, bank: str, terrain_suite: TerrainSuite | None = None
) -> tuple[EvaluationCase, ...]:
    """Build a fixed, ordered bank; deterministic once and sampled N/layout."""
    if bank not in BANKS:
        raise ValueError("unknown Step 1 bank")
    split, samples, seed_base = BANKS[bank]
    if split == "canonical":
        layouts = ("canonical",)
    elif bank.startswith("terrain"):
        if terrain_suite is None:
            raise ValueError("terrain bank requires the accepted terrain suite")
        layouts = tuple(row.layout_id for row in terrain_suite.for_split(split))
    elif bank.startswith("open_regression"):
        layouts = _stable_open_subset(suite, split, 48 if split == "validation" else 96)
    else:
        layouts = tuple(row.layout_id for row in suite.for_split(split))
    result = []
    milestone = (
        "step2"
        if bank
        in {
            "terrain_validation",
            "terrain_final",
            "open_regression_validation",
            "open_regression_final",
            "canonical_terrain_validation",
            "canonical_terrain_final",
        }
        else "step1"
    )
    for index, layout_id in enumerate(layouts):
        engine_seed = seed_base + index
        for sample in range(-1, samples):
            deterministic = sample == -1
            label = "det" if deterministic else f"sample-{sample:03d}"
            result.append(
                EvaluationCase(
                    f"{milestone}-{bank}-{index:03d}-{label}",
                    bank,
                    layout_id,
                    split,
                    engine_seed,
                    seed_base + 10_000 + index * (samples + 1) + sample + 1,
                    deterministic,
                )
            )
    return tuple(result)


def build_terrain_profile_cases(
    suite: PlacementSuite,
    bank: str,
    terrain_suite: TerrainSuite,
    profile: str,
) -> tuple[EvaluationCase, ...]:
    """Filter an existing terrain bank without changing its case identities."""
    return build_terrain_profiles_cases(suite, bank, terrain_suite, (profile,))


def build_terrain_profiles_cases(
    suite: PlacementSuite,
    bank: str,
    terrain_suite: TerrainSuite,
    profiles: tuple[str, ...],
) -> tuple[EvaluationCase, ...]:
    """Filter an existing terrain bank to profiles without changing identities."""
    if not bank.startswith("terrain"):
        raise ValueError("terrain profile filtering requires a terrain bank")
    if not profiles or len(set(profiles)) != len(profiles):
        raise ValueError("terrain profiles must be nonempty and unique")
    if any(profile not in PROFILES for profile in profiles):
        raise ValueError("unknown terrain profile")
    split = BANKS[bank][0]
    layout_ids = {
        row.layout_id
        for profile in profiles
        for row in terrain_suite.for_profile(split, profile)
    }
    cases = tuple(
        case
        for case in build_cases(suite, bank, terrain_suite)
        if case.layout_id in layout_ids
    )
    if not cases:
        raise ValueError("terrain profile has no cases in the selected bank")
    return cases


def cases_digest(cases: tuple[EvaluationCase, ...]) -> str:
    payload = [asdict(case) for case in cases]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class ReferenceControllerPolicy:
    """Per-case engine-verified witness; never used for policy training."""

    label = "reference-controller"

    def __init__(self) -> None:
        self._actions = ()

    def prepare(self, env) -> None:
        if env._layout is None:
            actions = INITIAL_VICTORY_TRACE.actions
        elif isinstance(env._layout, TerrainLayout):
            actions = verify_terrain_win(env.game.scenario).actions
        else:
            actions = verify_placement_win(env.game.scenario).actions
        self._actions = tuple(actions)

    def choose(self, observation, mask, *, step, deterministic, rng) -> int:
        if step >= len(self._actions):
            raise RuntimeError("reference witness ended before capture")
        action = self._actions[step]
        if isinstance(observation, dict):
            key = np.asarray(action_key(action), dtype=np.int32)
            rows = np.flatnonzero(
                np.all(observation["candidate_keys"] == key, axis=1) & mask
            )
            if len(rows) != 1:
                raise RuntimeError("reference action is absent from candidate list")
            return int(rows[0])
        return encode_action(action)


def _mean(rows: list[dict], key: str) -> float | None:
    return None if not rows else float(fmean(row[key] for row in rows))


def _cluster_interval(
    rows: list[dict], *, replicates: int = 1000
) -> list[float] | None:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["layout_id"]].append(
            float(row["outcome"] == Outcome.CITY_CAPTURED.value)
        )
    if len(grouped) < 2:
        return None
    means = np.asarray([fmean(group) for group in grouped.values()])
    rng = np.random.default_rng(20261013)
    indices = rng.integers(0, len(means), size=(replicates, len(means)))
    values = means[indices].mean(axis=1)
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def _group_summary(rows: list[dict], *, canonical: bool = False) -> dict:
    wins = [row for row in rows if row["outcome"] == Outcome.CITY_CAPTURED.value]
    timeouts = [row for row in rows if row["outcome"] == Outcome.TURN_LIMIT.value]
    count = len(rows)
    return {
        "episodes": count,
        "layouts": len({row["layout_id"] for row in rows}),
        "captures": len(wins),
        "capture_rate": len(wins) / count if count else None,
        "capture_rate_interval95": list(wilson_interval(len(wins), count))
        if canonical and count > 1
        else _cluster_interval(rows)
        if count
        else None,
        "mean_capture_turn": _mean(wins, "turn"),
        "mean_capture_actions": _mean(wins, "action_count"),
        "mean_actions": _mean(rows, "action_count"),
        "mean_timeout_city_hp": _mean(timeouts, "city_hp"),
        "deaths": sum(3 - row["alive_attackers"] for row in rows),
        "zero_hp_uncaptured": sum(row["zero_hp_uncaptured"] for row in rows),
        "reached_zero_hp_uncaptured": sum(
            row["reached_zero_hp_uncaptured"] for row in rows
        ),
        "outcomes": dict(Counter(row["outcome"] for row in rows)),
    }


@dataclass(frozen=True, slots=True)
class PlacementReport:
    policy: str
    bank: str
    config: AgentConfig
    suite_digest: str | None
    case_digest: str
    episodes: tuple[dict, ...]
    elapsed_seconds: float
    replays: dict[str, ReplayRecord]
    sidecars: dict[str, dict]
    observation_version: int = 3
    placement_suite_digest: str | None = None
    model_family: str = LEGACY_MLP
    candidate_capacity: int = DEFAULT_CANDIDATE_CAPACITY

    @property
    def summary(self) -> dict:
        rows = list(self.episodes)
        dimensions = {
            "distance_stratum": ("2", "3", "4+"),
            "direction_sector": tuple(range(6)),
            "city_location": ("interior", "edge", "corner"),
        }
        if self.bank.startswith("terrain"):
            dimensions.update(
                {
                    "terrain_profile": PROFILES,
                    "hill_count": tuple(sorted({row["hill_count"] for row in rows})),
                    "mountain_count": tuple(
                        sorted({row["mountain_count"] for row in rows})
                    ),
                    "river_edge_count": tuple(
                        sorted({row["river_edge_count"] for row in rows})
                    ),
                }
            )
        tags = {
            name: {
                str(value): _group_summary([row for row in rows if row[name] == value])
                for value in values
            }
            for name, values in dimensions.items()
        }
        tags_by_mode = {
            name: {
                str(value): {
                    mode: _group_summary(
                        [
                            row
                            for row in rows
                            if row[name] == value
                            and row["deterministic"] == (mode == "deterministic")
                        ]
                    )
                    for mode in ("deterministic", "stochastic")
                }
                for value in values
            }
            for name, values in dimensions.items()
        }
        if self.bank.startswith(("placement", "open_regression", "terrain")):
            tags["edge_start"] = {
                edge: _group_summary(
                    [row for row in rows if edge in row["edge_starts"]]
                )
                for edge in ("north", "south", "west", "east")
            }
            tags_by_mode["edge_start"] = {
                edge: {
                    mode: _group_summary(
                        [
                            row
                            for row in rows
                            if edge in row["edge_starts"]
                            and row["deterministic"] == (mode == "deterministic")
                        ]
                    )
                    for mode in ("deterministic", "stochastic")
                }
                for edge in ("north", "south", "west", "east")
            }
        return {
            "policy": self.policy,
            "bank": self.bank,
            "episodes": len(rows),
            "deterministic": _group_summary(
                [r for r in rows if r["deterministic"]],
                canonical=self.bank.startswith("canonical"),
            ),
            "stochastic": _group_summary(
                [r for r in rows if not r["deterministic"]],
                canonical=self.bank.startswith("canonical"),
            ),
            "by_tag": tags
            if self.bank.startswith(("placement", "open_regression", "terrain"))
            else {},
            "by_tag_mode": tags_by_mode
            if self.bank.startswith(("placement", "open_regression", "terrain"))
            else {},
            "invalid_actions": 0,
            "elapsed_seconds": self.elapsed_seconds,
        }

    def to_dict(self) -> dict:
        return {
            "evaluation_version": REPORT_VERSION
            if is_candidate_model_family(self.model_family)
            else 5,
            "case_bank_version": CASE_BANK_VERSION,
            "environment_spec_version": EnvironmentSpec().version,
            "contract_versions": model_contract_versions(
                self.model_family, observation_version=self.observation_version
            ),
            "model_family": self.model_family,
            "candidate_capacity": self.candidate_capacity
            if is_candidate_model_family(self.model_family)
            else None,
            "suite_digest": self.suite_digest,
            "terrain_suite_digest": self.suite_digest
            if self.bank.startswith("terrain")
            else None,
            "placement_suite_digest": self.placement_suite_digest,
            "case_digest": self.case_digest,
            "config": self.config.to_dict(),
            "reward_parameters": reward_parameters(self.config),
            "summary": self.summary,
            "episodes": list(self.episodes),
            "representative_replays": {
                key: value.digest for key, value in self.replays.items()
            },
        }


def placement_selection_score(
    placement: PlacementReport, canonical: PlacementReport
) -> tuple:
    """Lexicographic gate/placement wins/speed; retain earlier on exact tie."""
    if (
        placement.bank != "placement_validation"
        or canonical.bank != "canonical_validation"
    ):
        raise ValueError("selection requires Step 1 validation banks")
    if placement.policy != canonical.policy or placement.config != canonical.config:
        raise ValueError("selection reports must use the same policy and config")
    if not placement.episodes or not canonical.episodes:
        raise ValueError("selection requires nonempty reports")
    p, c = placement.summary, canonical.summary
    gate = (
        c["deterministic"]["capture_rate"] == 1
        and c["stochastic"]["capture_rate"] >= 0.9
    )
    turns = p["stochastic"]["mean_capture_turn"]
    actions = p["stochastic"]["mean_capture_actions"]
    return (
        int(gate),
        p["deterministic"]["capture_rate"],
        p["stochastic"]["capture_rate"],
        -math.inf if turns is None else -turns,
        -math.inf if actions is None else -actions,
    )


def terrain_selection_score(
    terrain: PlacementReport,
    open_regression: PlacementReport,
    canonical: PlacementReport,
) -> tuple:
    """Rank retention gates before terrain learning, then successful efficiency."""
    if (
        terrain.bank != "terrain_validation"
        or open_regression.bank != "open_regression_validation"
        or canonical.bank != "canonical_terrain_validation"
    ):
        raise ValueError("terrain selection requires all three validation banks")
    if (
        len({terrain.policy, open_regression.policy, canonical.policy}) != 1
        or len({terrain.config, open_regression.config, canonical.config}) != 1
    ):
        raise ValueError("selection reports must use the same policy and config")
    if not terrain.episodes or not open_regression.episodes or not canonical.episodes:
        raise ValueError("selection requires nonempty reports")
    t, o, c = terrain.summary, open_regression.summary, canonical.summary
    canonical_gate = (
        c["deterministic"]["capture_rate"] == 1
        and c["stochastic"]["capture_rate"] >= 0.9
    )
    open_gate = (
        o["deterministic"]["capture_rate"] >= 0.85
        and o["stochastic"]["capture_rate"] >= 0.85
    )
    turns = t["stochastic"]["mean_capture_turn"]
    actions = t["stochastic"]["mean_capture_actions"]
    return (
        int(canonical_gate),
        int(open_gate),
        t["deterministic"]["capture_rate"],
        t["stochastic"]["capture_rate"],
        -math.inf if turns is None else -turns,
        -math.inf if actions is None else -actions,
    )


def terrain_subset_selection_score(
    terrain: PlacementReport, profiles: tuple[str, ...]
) -> tuple:
    """Rank a terrain subset directly, without making retention a selection gate."""
    if terrain.bank != "terrain_validation" or not terrain.episodes:
        raise ValueError("terrain-subset selection requires validation episodes")
    if {row["terrain_profile"] for row in terrain.episodes} != set(profiles):
        raise ValueError("terrain-subset selection received unexpected profiles")
    summary = terrain.summary
    turns = summary["stochastic"]["mean_capture_turn"]
    actions = summary["stochastic"]["mean_capture_actions"]
    return (
        summary["deterministic"]["capture_rate"],
        summary["stochastic"]["capture_rate"],
        -math.inf if turns is None else -turns,
        -math.inf if actions is None else -actions,
    )


def mountain_selection_score(terrain: PlacementReport) -> tuple:
    """Rank mountain learning directly, without making retention a selection gate."""
    return terrain_subset_selection_score(terrain, ("mountains",))


def audit_candidate_sidecar(record: ReplayRecord, sidecar: dict) -> None:
    """Rebuild every saved candidate list from standalone replay state."""
    family = sidecar.get("model_family")
    if family == CANDIDATE_SCORER:
        audit_candidate_steps(record, sidecar.get("steps"))
    elif is_candidate_model_family(family):
        audit_entity_candidate_steps(record, sidecar.get("steps"))


def evaluate_cases(
    policy: Policy,
    suite: PlacementSuite,
    cases: tuple[EvaluationCase, ...],
    *,
    config: AgentConfig = AgentConfig(),
    terrain_suite: TerrainSuite | None = None,
    model_family: str | None = None,
    candidate_capacity: int = DEFAULT_CANDIDATE_CAPACITY,
) -> PlacementReport:
    """Evaluate explicit cases with private envs and no caller RNG side effects."""
    if not cases or len({case.case_id for case in cases}) != len(cases):
        raise ValueError("cases must be nonempty with unique IDs")
    bank = cases[0].bank
    if any(case.bank != bank for case in cases):
        raise ValueError("evaluation cannot mix case banks")
    if isinstance(policy, (UntrainedPolicy, ModelPolicy)) and policy.config != config:
        raise ValueError("policy and evaluation config must match")
    policy_family = getattr(policy, "model_family", None)
    if model_family is None:
        model_family = policy_family or LEGACY_MLP
    if policy_family is not None and policy_family != model_family:
        raise ValueError("policy and evaluation model families must match")
    if policy_family is not None:
        candidate_capacity = policy.candidate_capacity
    if isinstance(policy, RandomLegalPolicy) and any(c.deterministic for c in cases):
        raise ValueError("random baseline has no deterministic policy")
    split = BANKS[bank][0]
    historical = (
        isinstance(policy, ModelPolicy) and policy.environment.observation_version == 2
    )
    if bank.startswith("terrain"):
        if terrain_suite is None:
            raise ValueError("terrain evaluation requires a terrain suite")
        if historical:
            raise ValueError("historical observation v2 cannot evaluate terrain")
        environment = EnvironmentSpec.terrain_fixed(
            split, suite_digest=terrain_suite.digest
        )
    elif historical:
        environment = EnvironmentSpec.from_dict(
            {
                "version": 1,
                "mode": "canonical" if split == "canonical" else "fixed",
                "family": None if split == "canonical" else "open-siege-placements-v1",
                "suite_digest": None if split == "canonical" else suite.digest,
                "split": None if split == "canonical" else split,
                "canonical_probability": 0.0,
            }
        )
    else:
        environment = (
            EnvironmentSpec()
            if split == "canonical"
            else EnvironmentSpec.fixed(split, suite_digest=suite.digest)
        )
    env = make_environment(
        model_family,
        config=config,
        environment=environment,
        suite=None if split == "canonical" else suite,
        terrain_suite=terrain_suite if bank.startswith("terrain") else None,
        candidate_capacity=candidate_capacity,
    )
    episodes, replays, sidecars = [], {}, {}
    started = perf_counter()
    try:
        with (
            preserve_random_state(include_mps=policy_uses_mps(policy)),
            cpu_threads(config.torch_threads),
        ):
            for case in cases:
                seed_sampling(case.sampling_seed)
                rng = np.random.default_rng(case.sampling_seed)
                options = (
                    None
                    if split == "canonical"
                    else {"layout_id": case.layout_id, "engine_seed": case.engine_seed}
                )
                observation, opening_info = env.reset(
                    seed=case.engine_seed, options=options
                )
                if opening_info["layout_id"] != case.layout_id:
                    raise RuntimeError("case selected a different layout")
                if isinstance(policy, ReferenceControllerPolicy):
                    policy.prepare(env)
                rewards = []
                action_audits = []
                action_counts = {
                    kind: 0 for kind in ("move", "melee", "ranged", "end_turn")
                }
                reached_zero = False
                for step in range(EVALUATION_ACTION_LIMIT):
                    mask = env.action_masks()
                    policy_observation = (
                        {key: value.copy() for key, value in observation.items()}
                        if isinstance(observation, dict)
                        else observation.copy()
                    )
                    selected = policy.choose(
                        policy_observation,
                        mask.copy(),
                        step=step,
                        deterministic=case.deterministic,
                        rng=rng,
                    )
                    selected_index = (
                        int(selected)
                        if is_candidate_model_family(model_family)
                        else normalize_action_id(selected)
                    )
                    if not 0 <= selected_index < len(mask) or not mask[selected_index]:
                        raise RuntimeError(
                            f"{policy.label} requested masked action {selected_index} in {case.case_id}"
                        )
                    if isinstance(env, CandidateCivSiegeEnv):
                        decision = env.candidate_snapshot
                        typed_action = decision.actions[selected_index]
                        action_audits.append(
                            {
                                "engine_action_index": step,
                                "candidate_index": selected_index,
                                "typed_action_key": list(
                                    decision.action_keys[selected_index]
                                ),
                                "candidate_list_digest": decision.decision_digest,
                                "candidate_count": decision.candidate_count,
                                "candidate_episode_identity": decision.episode_identity,
                                "descriptor_version": decision.descriptor_version,
                            }
                        )
                    else:
                        typed_action = decode_action(selected_index)
                        action_audits.append(
                            {
                                "engine_action_index": step,
                                "action_id": selected_index,
                            }
                        )
                    observation, reward, terminated, truncated, info = env.step(
                        selected_index
                    )
                    if truncated or info["invalid_action"]:
                        raise RuntimeError("invalid or truncated evaluation step")
                    if isinstance(env, EntityCivSiegeEnv):
                        action_audits[-1].update(
                            defender_phase_actions=[
                                encode_typed_action(action)
                                for action in info["defender_phase_actions"]
                            ],
                            defender_phase_damage_to_attackers=info[
                                "defender_phase_damage_to_attackers"
                            ],
                        )
                    reached_zero |= bool(info["city_active"] and info["city_hp"] == 0)
                    rewards.append(
                        (reward, info["task_reward"], info["shaping_reward"])
                    )
                    action_counts[typed_action_kind(typed_action)] += 1
                    if terminated:
                        break
                else:
                    raise RuntimeError(f"case {case.case_id} exceeded action bound")
                snapshot = env.game.snapshot()
                layout = env._layout
                typed_sequence = tuple(
                    encode_typed_action(action) for action in env.game.actions
                )
                legacy_sequence = (
                    tuple(encode_action(action) for action in env.game.actions)
                    if model_family == LEGACY_MLP
                    else None
                )
                episode = {
                    **asdict(case),
                    "suite_digest": terrain_suite.digest
                    if bank.startswith("terrain")
                    else suite.digest
                    if split != "canonical"
                    else None,
                    "terrain_suite_digest": terrain_suite.digest
                    if bank.startswith("terrain")
                    else None,
                    "placement_suite_digest": suite.digest
                    if split != "canonical"
                    else None,
                    "scenario_family": opening_info["scenario_family"],
                    "base_placement_id": opening_info["base_placement_id"],
                    "distance_stratum": None
                    if layout is None
                    else layout.distance_stratum,
                    "direction_sector": None
                    if layout is None
                    else layout.direction_sector,
                    "city_location": None if layout is None else layout.city_location,
                    "edge_starts": () if layout is None else layout.edge_starts,
                    "terrain_profile": None
                    if not isinstance(layout, TerrainLayout)
                    else layout.profile,
                    "hill_count": 0
                    if not isinstance(layout, TerrainLayout)
                    else layout.hill_count,
                    "mountain_count": 0
                    if not isinstance(layout, TerrainLayout)
                    else layout.mountain_count,
                    "river_edge_count": 0
                    if not isinstance(layout, TerrainLayout)
                    else layout.river_edge_count,
                    "outcome": snapshot.outcome.value,
                    "turn": snapshot.turn,
                    "action_count": len(typed_sequence),
                    "alive_attackers": sum(unit.alive for unit in snapshot.units),
                    "city_hp": snapshot.cities[0].hp,
                    "zero_hp_uncaptured": bool(
                        snapshot.cities[0].active and snapshot.cities[0].hp == 0
                    ),
                    "reached_zero_hp_uncaptured": reached_zero,
                    "task_return": sum(row[1] for row in rewards),
                    "shaping_return": sum(row[2] for row in rewards),
                    "total_return": sum(row[0] for row in rewards),
                    "discounted_task_return": sum(
                        config.gamma**i * row[1] for i, row in enumerate(rewards)
                    ),
                    "discounted_shaping_return": sum(
                        config.gamma**i * row[2] for i, row in enumerate(rewards)
                    ),
                    "outcome_score": info["outcome_score"],
                    "action_counts": action_counts,
                    "action_sequence_sha256": hashlib.sha256(
                        json.dumps(
                            typed_sequence, sort_keys=True, separators=(",", ":")
                        ).encode()
                    ).hexdigest(),
                }
                episodes.append(episode)
                outcome_key = (
                    "success"
                    if snapshot.outcome == Outcome.CITY_CAPTURED
                    else "failure"
                )
                profile = layout.profile if isinstance(layout, TerrainLayout) else None
                tag = profile or (layout.distance_stratum if layout else "canonical")
                key = f"{'det' if case.deterministic else 'sample'}-{tag}-{outcome_key}"
                if key not in replays:
                    record = record_game(env.game)
                    replays[key] = record
                    sidecars[key] = {
                        "sidecar_version": SIDECAR_VERSION
                        if is_candidate_model_family(model_family)
                        else 4,
                        "case": asdict(case),
                        "suite_digest": episode["suite_digest"],
                        "environment_spec": environment.to_dict(),
                        "replay_digest": record.digest,
                        "contract_versions": model_contract_versions(
                            model_family,
                            observation_version=environment.observation_version,
                        ),
                        "model_family": model_family,
                        "candidate_capacity": candidate_capacity
                        if is_candidate_model_family(model_family)
                        else None,
                        "checkpoint_sha256": getattr(
                            policy, "checkpoint_identity", None
                        ),
                        "reward_parameters": reward_parameters(config),
                        "policy": policy.label,
                        "typed_actions": list(typed_sequence),
                        "action_ids": None
                        if legacy_sequence is None
                        else list(legacy_sequence),
                        "steps": [
                            {
                                **audit,
                                "typed_action": typed_action,
                                "reward": row[0],
                                "task_reward": row[1],
                                "shaping_reward": row[2],
                            }
                            for audit, typed_action, row in zip(
                                action_audits, typed_sequence, rewards
                            )
                        ],
                        "episode": episode,
                    }
    finally:
        env.close()
    return PlacementReport(
        policy.label,
        bank,
        config,
        terrain_suite.digest
        if bank.startswith("terrain")
        else suite.digest
        if split != "canonical"
        else None,
        cases_digest(cases),
        tuple(episodes),
        perf_counter() - started,
        replays,
        sidecars,
        environment.observation_version,
        suite.digest if split != "canonical" else None,
        model_family,
        candidate_capacity,
    )


def save_placement_report(report: PlacementReport, directory: str | Path) -> Path:
    """Save a versioned report and standalone engine-verifiable replays."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "cases.json").write_text(
        json.dumps(
            [
                {key: row[key] for key in EvaluationCase.__dataclass_fields__}
                for row in report.episodes
            ],
            indent=2,
        )
        + "\n"
    )
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    data = report.to_dict()
    data["provenance"] = {
        "git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "uv_lock_sha256": hashlib.sha256((root / "uv.lock").read_bytes()).hexdigest(),
        "python": platform.python_version(),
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
    for key, replay in report.replays.items():
        replay.verify()
        audit_candidate_sidecar(replay, report.sidecars[key])
        replay.save(directory / f"{key}.json")
        (directory / f"{key}.rl.json").write_text(
            json.dumps(report.sidecars[key], indent=2, allow_nan=False) + "\n"
        )
    return directory


def compare_saved_reports(paths: tuple[str | Path, ...]) -> dict:
    """Compare Step 1 policies on exactly identical explicit case sets."""
    if not paths:
        raise ValueError("comparison needs at least one report")
    reports = [json.loads(Path(path).read_text()) for path in paths]
    for report in reports:
        if report.get("evaluation_version") not in (3, 4, 5, REPORT_VERSION):
            raise ValueError(
                "Step 1 comparison requires v3/v4 placement reports; historical older reports use rl.compare"
            )
        if report["summary"]["episodes"] != len(report["episodes"]):
            raise ValueError("report episode count mismatch")
    first = reports[0]
    if any(
        (report["case_digest"], report["suite_digest"], report["summary"]["bank"])
        != (first["case_digest"], first["suite_digest"], first["summary"]["bank"])
        for report in reports[1:]
    ):
        raise ValueError("comparison reports use different cases, banks, or suites")
    return {
        "comparison_version": 1,
        "bank": first["summary"]["bank"],
        "case_digest": first["case_digest"],
        "suite_digest": first["suite_digest"],
        "policies": [
            {
                "policy": report["summary"]["policy"],
                "deterministic": report["summary"]["deterministic"],
                "stochastic": report["summary"]["stochastic"],
                "source": str(Path(path).resolve()),
            }
            for path, report in zip(paths, reports)
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate fixed Step 1 placement cases"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--baseline", choices=("reference", "random", "untrained"))
    source.add_argument("--model", type=Path)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--terrain-suite", type=Path)
    parser.add_argument("--bank", choices=tuple(BANKS), required=True)
    parser.add_argument(
        "--mode", choices=("all", "deterministic", "stochastic"), default="all"
    )
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument("--model-family", choices=MODEL_FAMILIES, default=LEGACY_MLP)
    parser.add_argument(
        "--candidate-capacity", type=int, default=DEFAULT_CANDIDATE_CAPACITY
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--experiment-root",
        type=Path,
        help="charge elapsed evaluation time to a separate experiment ledger",
    )
    parser.add_argument("--experiment-max-seconds", type=float, default=7_200.0)
    parser.add_argument("--experiment-max-actions", type=int, default=3_000_000)
    args = parser.parse_args(argv)
    try:
        budget = (
            None
            if args.experiment_root is None
            else ExperimentBudget(
                args.experiment_root,
                max_actions=args.experiment_max_actions,
                max_seconds=args.experiment_max_seconds,
            )
        )
        if budget is not None:
            budget._name(args.output)
            if budget.summary()["remaining_seconds"] <= 0:
                raise ValueError("Step 1 experiment wall-time cap is exhausted")
        started = perf_counter()
        suite = PlacementSuite.load(args.suite)
        terrain_suite = (
            None
            if args.terrain_suite is None
            else TerrainSuite.load(args.terrain_suite, args.suite)
        )
        if args.bank.startswith("terrain") != (terrain_suite is not None):
            raise ValueError(
                "terrain banks require --terrain-suite; other banks must omit it"
            )
        cases = build_cases(suite, args.bank, terrain_suite)
        if args.mode != "all":
            cases = tuple(
                row
                for row in cases
                if row.deterministic == (args.mode == "deterministic")
            )
        if args.baseline == "reference":
            policy = ReferenceControllerPolicy()
        elif args.baseline == "random":
            policy = RandomLegalPolicy()
            cases = tuple(row for row in cases if not row.deterministic)
        elif args.baseline == "untrained":
            policy = UntrainedPolicy(
                seed=args.model_seed,
                model_family=args.model_family,
                candidate_capacity=args.candidate_capacity,
            )
        else:
            policy = ModelPolicy.load(args.model)
        config = (
            policy.config
            if isinstance(policy, (UntrainedPolicy, ModelPolicy))
            else AgentConfig()
        )
        report = evaluate_cases(
            policy,
            suite,
            cases,
            config=config,
            terrain_suite=terrain_suite,
            model_family=getattr(policy, "model_family", args.model_family),
            candidate_capacity=getattr(
                policy, "candidate_capacity", args.candidate_capacity
            ),
        )
        save_placement_report(report, args.output)
        if budget is not None:
            budget.charge_evaluation(
                args.output, elapsed_seconds=perf_counter() - started
            )
        print(json.dumps(report.summary, indent=2, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        parser.exit(2, f"Siege evaluation error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
