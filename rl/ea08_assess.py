"""Bounded EA08 variable-board and roster execution assessment."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from engine.scenarios import (
    CityPlacement,
    InitialSiegeScenario,
    ScenarioSpec,
    UnitPlacement,
)
from engine.types import Feature, Owner, Terrain, UnitKind
from rl.baselines import (
    ModelPolicy,
    cpu_threads,
    policy_uses_mps,
    preserve_random_state,
    seed_sampling,
)
from rl.entity_env import EntityCivSiegeEnv
from rl.entity_observation import (
    CITY_TOKEN_OFFSET,
    MAX_CITIES,
    MAX_TILES,
    MAX_UNITS,
    TOKEN_CAPACITY,
    UNIT_TOKEN_OFFSET,
)
from rl.entity_preflight import maximum_entity_scenario
from rl.model import ENTITY_ATTENTION_SCORER
from rl.placement_evaluate import typed_action_kind

ASSESSMENT_VERSION = 1
CASE_NAMES = ("small-4x4", "canonical-6x6", "rectangular-8x5", "maximum-12x12")


def small_entity_scenario() -> ScenarioSpec:
    """Minimum-roster fixture below the trained board and roster sizes."""
    return ScenarioSpec(
        name="entity-ea08-small",
        version=1,
        width=4,
        height=4,
        units=(UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (1, 1)),),
        cities=(CityPlacement(Owner.DEFENDER, (2, 2)),),
        terrain=((int(Terrain.PLAINS),) * 4,) * 4,
        features=((int(Feature.NONE),) * 4,) * 4,
    )


def rectangular_entity_scenario() -> ScenarioSpec:
    """Fixed rectangular fixture with mixed unit kinds, owners, and terrain."""
    width, height = 8, 5
    terrain = [[int(Terrain.PLAINS)] * width for _ in range(height)]
    features = [[int(Feature.NONE)] * width for _ in range(height)]
    terrain[0][3] = int(Terrain.HILLS)
    terrain[0][4] = int(Terrain.MOUNTAINS)
    features[3][3] = int(Feature.WOODS)
    return ScenarioSpec(
        name="entity-ea08-rectangular",
        version=1,
        width=width,
        height=height,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 1)),
            UnitPlacement(Owner.ATTACKER, UnitKind.SLINGER, (3, 1)),
            UnitPlacement(Owner.ATTACKER, UnitKind.ARCHER, (1, 2)),
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (4, 2)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (1, 6)),
            UnitPlacement(Owner.DEFENDER, UnitKind.SLINGER, (3, 6)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (2, 7)),),
        terrain=tuple(tuple(row) for row in terrain),
        features=tuple(tuple(row) for row in features),
        rivers=(((2, 3), (2, 4)),),
    )


def scenario_for_case(case: str) -> ScenarioSpec:
    if case == "small-4x4":
        return small_entity_scenario()
    if case == "canonical-6x6":
        return InitialSiegeScenario()
    if case == "rectangular-8x5":
        return rectangular_entity_scenario()
    if case == "maximum-12x12":
        return maximum_entity_scenario()
    raise ValueError(f"unknown EA08 assessment case: {case}")


def _assert_references(observation: dict[str, np.ndarray]) -> None:
    valid = {0}
    valid.update(1 + np.flatnonzero(observation["tile_mask"]))
    valid.update(UNIT_TOKEN_OFFSET + np.flatnonzero(observation["unit_mask"]))
    valid.update(CITY_TOKEN_OFFSET + np.flatnonzero(observation["city_mask"]))
    objective = int(observation["objective_ref"][0])
    if objective not in valid:
        raise RuntimeError("objective reference does not name a live entity")
    count = int(observation["candidate_mask"].sum())
    for reference in observation["candidate_refs"][:count].flat:
        if int(reference) != -1 and int(reference) not in valid:
            raise RuntimeError("candidate reference does not name a live entity")


def assess_policy(policy: ModelPolicy, *, transitions: int = 32, seed: int = 80_800):
    """Run fixed, non-learning execution checks over heterogeneous fixtures."""
    if policy.model_family != ENTITY_ATTENTION_SCORER:
        raise ValueError("EA08 assessment requires an entity-attention policy")
    if type(transitions) is not int or transitions <= 0 or transitions > 140:
        raise ValueError("assessment transitions must be an integer in [1, 140]")
    openings, results = [], []
    with (
        preserve_random_state(include_mps=policy_uses_mps(policy)),
        cpu_threads(policy.config.torch_threads),
    ):
        seed_sampling(seed)
        for case_index, case in enumerate(CASE_NAMES):
            scenario = scenario_for_case(case)
            env = EntityCivSiegeEnv(scenario=scenario, config=policy.config)
            try:
                observation, _ = env.reset(seed=seed + case_index)
                if not env.observation_space.contains(observation):
                    raise RuntimeError("opening observation is outside the Gym space")
                _assert_references(observation)
                openings.append(
                    {name: value.copy() for name, value in observation.items()}
                )
                opening_candidates = env.candidate_snapshot.candidate_count
                max_candidates = opening_candidates
                invalid_actions = 0
                completed_episodes = 0
                outcomes: Counter[str] = Counter()
                action_counts: Counter[str] = Counter()
                active_owners: set[str] = set()
                for index in range(transitions):
                    mask = env.action_masks()
                    active_owners.add(env.game.state.active_owner.name.lower())
                    action, _ = policy.model.predict(
                        observation,
                        action_masks=mask,
                        deterministic=index % 2 == 0,
                    )
                    selected = int(np.asarray(action).item())
                    if not 0 <= selected < len(mask) or not mask[selected]:
                        raise RuntimeError("policy selected an invalid candidate")
                    typed = env.candidate_snapshot.actions[selected]
                    action_counts[typed_action_kind(typed)] += 1
                    observation, _, terminated, truncated, info = env.step(selected)
                    invalid_actions += int(info["invalid_action"])
                    if truncated or invalid_actions:
                        raise RuntimeError(
                            "EA08 fixture produced an invalid transition"
                        )
                    if not env.observation_space.contains(observation):
                        raise RuntimeError(
                            "stepped observation is outside the Gym space"
                        )
                    _assert_references(observation)
                    max_candidates = max(
                        max_candidates, env.candidate_snapshot.candidate_count
                    )
                    if terminated:
                        completed_episodes += 1
                        outcomes[info["outcome"]] += 1
                        observation, _ = env.reset(
                            seed=seed + case_index * 1_000 + index + 1
                        )
                results.append(
                    {
                        "case": case,
                        "board": [scenario.width, scenario.height],
                        "units": len(scenario.units),
                        "attacker_units": sum(
                            unit.owner == Owner.ATTACKER for unit in scenario.units
                        ),
                        "defender_units": sum(
                            unit.owner == Owner.DEFENDER for unit in scenario.units
                        ),
                        "cities": len(scenario.cities),
                        "opening_tokens": int(
                            1
                            + openings[-1]["tile_mask"].sum()
                            + openings[-1]["unit_mask"].sum()
                            + openings[-1]["city_mask"].sum()
                        ),
                        "opening_candidates": opening_candidates,
                        "maximum_candidates_seen": max_candidates,
                        "transitions": transitions,
                        "completed_episodes": completed_episodes,
                        "outcomes": dict(outcomes),
                        "active_owners_seen": sorted(active_owners),
                        "action_counts": dict(action_counts),
                        "invalid_actions": invalid_actions,
                    }
                )
            finally:
                env.close()

        batch = {
            name: np.stack([opening[name] for opening in openings])
            for name in openings[0]
        }
        actions, _ = policy.model.predict(
            batch,
            action_masks=batch["candidate_mask"].astype(bool),
            deterministic=True,
        )
        batched_actions = np.asarray(actions).reshape(-1)
        batched_legal = all(
            batch["candidate_mask"][index, int(action)]
            for index, action in enumerate(batched_actions)
        )
        if not batched_legal:
            raise RuntimeError(
                "heterogeneous batched inference selected a masked action"
            )
    return {
        "assessment_version": ASSESSMENT_VERSION,
        "model_family": policy.model_family,
        "candidate_capacity": policy.candidate_capacity,
        "fixed_capacities": {
            "tiles": MAX_TILES,
            "units": MAX_UNITS,
            "cities": MAX_CITIES,
            "tokens": TOKEN_CAPACITY,
            "candidates": policy.candidate_capacity,
        },
        "transitions_per_case": transitions,
        "heterogeneous_batch_size": len(openings),
        "heterogeneous_batch_actions_legal": batched_legal,
        "cases": results,
    }


def assess_checkpoint(
    checkpoint: str | Path, *, transitions: int = 32, seed: int = 80_800
) -> dict:
    checkpoint = Path(checkpoint).resolve()
    policy = ModelPolicy.load(checkpoint)
    result = assess_policy(policy, transitions=transitions, seed=seed)
    result.update(
        checkpoint=str(checkpoint),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run bounded EA08 execution checks")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transitions", type=int, default=32)
    parser.add_argument("--seed", type=int, default=80_800)
    args = parser.parse_args(argv)
    try:
        report = assess_checkpoint(
            args.checkpoint, transitions=args.transitions, seed=args.seed
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(args.output)
        return 0
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(2, f"EA08 assessment error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
