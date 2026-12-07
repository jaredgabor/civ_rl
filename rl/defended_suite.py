"""Seeded defended-city layouts, capture witnesses, and locked split manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, deque
from dataclasses import dataclass, replace
from pathlib import Path

from engine.actions import Action, EndTurn, MeleeAttack, Move, RangedAttack
from engine.defended_scenarios import make_defended_city_scenario
from engine.game import Game
from engine.map import hex_distance
from engine.scenarios import ScenarioSpec
from engine.scripted_defender import (
    LEGACY_DEFENDER_POLICIES,
    DefenderPolicy,
    ScriptedDefender,
    sample_defender_policy,
)
from engine.types import Outcome, Owner, TargetKind, UnitKind
from replay.codec import (
    canonical_json,
    decode_action,
    decode_scenario,
    encode_action,
    encode_scenario,
)
from replay.record import record_game
from rl.environment_spec import EA08Suite

SUITE_VERSION = 1
DEFAULT_SEED = 20261021
MAX_LAYOUT_ATTEMPTS = 128
MAX_WITNESS_ACTIONS = 400
SPLITS = ("train", "validation", "test")
MIXTURE = {"defended": 0.75, "ea08": 0.20, "canonical": 0.05}

# Each shape/roster pairing belongs to only one split. The entire validation
# and test geometry is held out, not just the random seed.
TRAIN_DESIGN = (
    (6, 6, 3),
    (6, 8, 4),
    (8, 6, 5),
    (8, 8, 6),
    (10, 8, 3),
    (8, 10, 6),
)
VALIDATION_DESIGN = ((7, 7, 3), (7, 9, 5), (9, 7, 4), (10, 10, 6))
TEST_DESIGN = ((12, 8, 3), (8, 12, 6), (12, 12, 4), (11, 9, 5))
DESIGN = {
    "train": TRAIN_DESIGN,
    "validation": VALIDATION_DESIGN,
    "test": TEST_DESIGN,
}
REPEATS = {"train": 2, "validation": 1, "test": 1}


class CaptureWitnessError(RuntimeError):
    """A bounded attacker controller did not capture this layout."""


def _digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _case_id(identity: dict) -> str:
    scenario = dict(identity["scenario"])
    scenario["name"] = None
    signature = dict(identity, scenario=scenario)
    return (
        f"defended-{identity['split']}-{scenario['width']}x{scenario['height']}-"
        f"a{len(scenario['units']) - 1}-{_digest(signature)[:12]}"
    )


@dataclass(frozen=True, slots=True)
class DefendedCase:
    case_id: str
    split: str
    scenario_seed: int
    policy_seed: int
    policy: DefenderPolicy
    spec: ScenarioSpec

    def __post_init__(self) -> None:
        if self.split not in SPLITS or self.spec.name != self.case_id:
            raise ValueError("defended case split or identity is inconsistent")
        if type(self.scenario_seed) is not int or self.scenario_seed < 0:
            raise ValueError("scenario seed must be nonnegative")
        if type(self.policy_seed) is not int or self.policy_seed < 0:
            raise ValueError("policy seed must be nonnegative")
        if sample_defender_policy(self.policy_seed) != self.policy:
            raise ValueError("policy seed does not select the recorded policy")
        if self.case_id != _case_id(self.identity):
            raise ValueError("defended case ID differs from its content")
        if not 4 <= self.spec.width <= 12 or not 4 <= self.spec.height <= 12:
            raise ValueError("defended case exceeds the entity board contract")
        if not 3 <= len(self.spec.units) - 1 <= 6:
            raise ValueError("defended case must contain 3–6 attackers")
        if any(
            unit.owner != Owner.ATTACKER or unit.kind != UnitKind.WARRIOR
            for unit in self.spec.units[:-1]
        ) or (
            self.spec.units[-1].owner != Owner.DEFENDER
            or self.spec.units[-1].kind != UnitKind.WARRIOR
        ):
            raise ValueError("D07 is warrior-defender, warrior-attacker only")
        if (
            hex_distance(self.spec.units[-1].position, self.spec.cities[0].position)
            != 2
        ):
            raise ValueError("defender must start two hexes from the city")
        generated = make_defended_city_scenario(
            self.scenario_seed,
            attacker_count=len(self.spec.units) - 1,
            width=self.spec.width,
            height=self.spec.height,
        )
        if encode_scenario(replace(generated, name=self.case_id)) != encode_scenario(
            self.spec
        ):
            raise ValueError("defended layout differs from its generator seed")

    @property
    def identity(self) -> dict:
        return {
            "split": self.split,
            "scenario_seed": self.scenario_seed,
            "policy_seed": self.policy_seed,
            "policy": self.policy.value,
            "scenario": encode_scenario(self.spec),
        }

    @property
    def width(self) -> int:
        return self.spec.width

    @property
    def height(self) -> int:
        return self.spec.height

    @property
    def attacker_count(self) -> int:
        return len(self.spec.units) - 1

    @property
    def defender_kind(self) -> UnitKind:
        return self.spec.units[-1].kind

    def to_dict(self) -> dict:
        return {"case_id": self.case_id, **self.identity}

    @classmethod
    def from_dict(cls, value: object) -> "DefendedCase":
        if not isinstance(value, dict) or set(value) != {
            "case_id",
            "split",
            "scenario_seed",
            "policy_seed",
            "policy",
            "scenario",
        }:
            raise ValueError("defended case has missing or unknown fields")
        return cls(
            case_id=value["case_id"],
            split=value["split"],
            scenario_seed=value["scenario_seed"],
            policy_seed=value["policy_seed"],
            policy=DefenderPolicy(value["policy"]),
            spec=decode_scenario(value["scenario"]),
        )


def _distance_to_city(game: Game, unit_id: int, start: tuple[int, int]) -> int | None:
    state = game.state
    city = state.cities.view(0).position
    if hex_distance(start, city) == 1:
        return 0
    occupied = {
        state.units.view(other).position
        for other in state.units.live_ids()
        if other != unit_id
    }
    goals = set(state.map.get_neighbors(*city)) - occupied
    queue = deque([(start, 0)])
    visited = {start}
    while queue:
        position, distance = queue.popleft()
        if position in goals:
            return distance
        for neighbor in state.map.get_neighbors(*position):
            if (
                neighbor not in visited
                and neighbor not in occupied
                and neighbor != city
                and state.map.is_passable(neighbor)
            ):
                visited.add(neighbor)
                queue.append((neighbor, distance + 1))
    return None


def _attacker_action(game: Game) -> Action:
    state = game.state
    legal = game.legal_actions()
    city_attacks = [
        action
        for action in legal
        if isinstance(action, MeleeAttack) and action.target_kind == TargetKind.CITY
    ]
    if city_attacks:
        return max(
            city_attacks,
            key=lambda action: (state.units.view(action.unit_id).hp, -action.unit_id),
        )
    unit_attacks = [
        action
        for action in legal
        if isinstance(action, (MeleeAttack, RangedAttack))
        and action.target_kind == TargetKind.UNIT
    ]
    if unit_attacks:
        return max(
            unit_attacks,
            key=lambda action: (state.units.view(action.unit_id).hp, -action.unit_id),
        )
    moves = []
    for action in legal:
        if not isinstance(action, Move):
            continue
        source = state.units.view(action.unit_id).position
        before = _distance_to_city(game, action.unit_id, source)
        after = _distance_to_city(game, action.unit_id, action.destination)
        if before is not None and after is not None and after < before:
            moves.append((after, before, action.unit_id, action.destination, action))
    if moves:
        return min(moves)[-1]
    return EndTurn(Owner.ATTACKER)


def capture_witness(case: DefendedCase) -> Game:
    """Execute a bounded constructive attacker policy against the case script."""
    game = Game(case.spec, seed=case.policy_seed)
    defender = ScriptedDefender(case.policy_seed)
    for _ in range(MAX_WITNESS_ACTIONS):
        if game.state.outcome is not None:
            break
        if game.state.active_owner != Owner.ATTACKER:
            raise CaptureWitnessError("attacker controller received a defender turn")
        action = _attacker_action(game)
        game.apply(action)
        if game.state.active_owner == Owner.DEFENDER and game.state.outcome is None:
            defender.run_phase(game)
    if game.state.outcome != Outcome.CITY_CAPTURED:
        raise CaptureWitnessError(
            f"capture witness ended with {game.state.outcome} at turn {game.state.turn}"
        )
    return game


def _new_case(
    split: str,
    width: int,
    height: int,
    attacker_count: int,
    rng: random.Random,
    policy: DefenderPolicy,
    used_seeds: set[int],
) -> DefendedCase:
    scenario_seed = rng.randrange(2**32)
    while scenario_seed in used_seeds:
        scenario_seed = rng.randrange(2**32)
    used_seeds.add(scenario_seed)
    policy_seed = rng.randrange(2**32)
    while policy_seed in used_seeds or sample_defender_policy(policy_seed) != policy:
        policy_seed = rng.randrange(2**32)
    used_seeds.add(policy_seed)
    base = make_defended_city_scenario(
        scenario_seed,
        attacker_count=attacker_count,
        width=width,
        height=height,
    )
    identity = {
        "split": split,
        "scenario_seed": scenario_seed,
        "policy_seed": policy_seed,
        "policy": policy.value,
        "scenario": encode_scenario(base),
    }
    case_id = _case_id(identity)
    return DefendedCase(
        case_id,
        split,
        scenario_seed,
        policy_seed,
        policy,
        replace(base, name=case_id),
    )


def _witness_row(case: DefendedCase, game: Game) -> dict:
    record = record_game(game)
    replay = Game(case.spec, seed=case.policy_seed)
    garrison_city_attacks = 0
    for action in game.actions:
        garrison_id = replay.state.unit_at(replay.state.cities.view(0).position)
        if (
            isinstance(action, MeleeAttack)
            and action.target_kind == TargetKind.CITY
            and garrison_id is not None
            and replay.state.units.view(garrison_id).owner == Owner.DEFENDER
        ):
            garrison_city_attacks += 1
        replay.apply(action)
    return {
        "case_id": case.case_id,
        "capture_turn": game.state.turn,
        "action_count": len(game.actions),
        "garrison_city_attacks": garrison_city_attacks,
        "replay_digest": record.digest,
        "actions": [encode_action(action) for action in game.actions],
    }


def generate_suite(seed: int = DEFAULT_SEED) -> tuple[dict, dict, dict]:
    if type(seed) is not int or seed < 0:
        raise ValueError("generator seed must be a nonnegative integer")
    rng = random.Random(seed)
    cases: list[DefendedCase] = []
    witnesses = []
    used_seeds: set[int] = set()
    attempts = 0
    rejected: Counter[str] = Counter()
    for split in SPLITS:
        for width, height, attacker_count in DESIGN[split]:
            for _ in range(REPEATS[split]):
                for policy in LEGACY_DEFENDER_POLICIES:
                    for _ in range(MAX_LAYOUT_ATTEMPTS):
                        attempts += 1
                        case = _new_case(
                            split,
                            width,
                            height,
                            attacker_count,
                            rng,
                            policy,
                            used_seeds,
                        )
                        try:
                            game = capture_witness(case)
                        except CaptureWitnessError as error:
                            rejected[str(error)] += 1
                            continue
                        cases.append(case)
                        witnesses.append(_witness_row(case, game))
                        break
                    else:
                        raise RuntimeError(
                            f"could not verify {split} {width}x{height} "
                            f"a{attacker_count} {policy.value}"
                        )
    payload = {
        "version": SUITE_VERSION,
        "generator_seed": seed,
        "sizes": dict(Counter(case.split for case in cases)),
        "cases": [case.to_dict() for case in cases],
    }
    payload["digest"] = _digest(payload)
    witness_payload = {
        "version": SUITE_VERSION,
        "suite_digest": payload["digest"],
        "witnesses": witnesses,
    }
    validated = validate_suite(payload)
    verify_witnesses(payload, validated, witness_payload)
    audit = {
        "suite_digest": payload["digest"],
        "attempts": attempts,
        "rejected": sum(rejected.values()),
        "rejection_reasons": dict(rejected),
        "by_split": dict(Counter(case.split for case in cases)),
        "by_policy": dict(Counter(case.policy.value for case in cases)),
        "by_shape": dict(Counter(f"{case.width}x{case.height}" for case in cases)),
        "by_attacker_count": dict(Counter(case.attacker_count for case in cases)),
        "max_witness_actions": max(row["action_count"] for row in witnesses),
        "garrison_cases": sum(row["garrison_city_attacks"] > 0 for row in witnesses),
        "garrison_cases_by_policy": dict(
            Counter(
                case.policy.value
                for case, row in zip(cases, witnesses, strict=True)
                if row["garrison_city_attacks"] > 0
            )
        ),
    }
    return payload, witness_payload, audit


def validate_suite(payload: object) -> tuple[DefendedCase, ...]:
    if not isinstance(payload, dict) or set(payload) != {
        "version",
        "generator_seed",
        "sizes",
        "cases",
        "digest",
    }:
        raise ValueError("defended suite has missing or unknown fields")
    if payload["version"] != SUITE_VERSION or payload["digest"] != _digest(
        {key: value for key, value in payload.items() if key != "digest"}
    ):
        raise ValueError("defended suite version or digest differs")
    if type(payload["cases"]) is not list:
        raise ValueError("defended suite cases must be an array")
    cases = tuple(DefendedCase.from_dict(row) for row in payload["cases"])
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("defended suite repeats a case")
    if payload["sizes"] != dict(Counter(case.split for case in cases)):
        raise ValueError("defended suite split sizes differ")
    if len(
        {seed for case in cases for seed in (case.scenario_seed, case.policy_seed)}
    ) != 2 * len(cases):
        raise ValueError("defended suite repeats a layout or policy seed")
    geometry_splits: dict[tuple, str] = {}
    for case in cases:
        city = case.spec.cities[0].position
        geometry = (
            tuple(
                sorted(
                    (row - city[0], col - city[1])
                    for row, col in (unit.position for unit in case.spec.units[:-1])
                )
            ),
            tuple(
                axis - origin
                for axis, origin in zip(case.spec.units[-1].position, city, strict=True)
            ),
        )
        previous = geometry_splits.setdefault(geometry, case.split)
        if previous != case.split:
            raise ValueError("defended start geometry leaks across splits")
    for split in SPLITS:
        expected = len(DESIGN[split]) * REPEATS[split]
        expected_design = Counter(
            (shape, policy)
            for shape in DESIGN[split]
            for _ in range(REPEATS[split])
            for policy in LEGACY_DEFENDER_POLICIES
        )
        actual_design = Counter(
            ((case.width, case.height, case.attacker_count), case.policy)
            for case in cases
            if case.split == split
        )
        if (
            len([case for case in cases if case.split == split]) != 3 * expected
            or actual_design != expected_design
        ):
            raise ValueError("defended suite does not match the frozen split design")
    return cases


def verify_witnesses(
    payload: dict, cases: tuple[DefendedCase, ...], witnesses: object
) -> None:
    if (
        not isinstance(witnesses, dict)
        or set(witnesses) != {"version", "suite_digest", "witnesses"}
        or witnesses["version"] != SUITE_VERSION
        or witnesses["suite_digest"] != payload["digest"]
    ):
        raise ValueError("defended witnesses do not match their suite")
    if type(witnesses["witnesses"]) is not list or len(witnesses["witnesses"]) != len(
        cases
    ):
        raise ValueError("defended witness count differs from the suite")
    by_id = {case.case_id: case for case in cases}
    if {row["case_id"] for row in witnesses["witnesses"]} != set(by_id):
        raise ValueError("defended witness IDs differ from the suite")
    for witness in witnesses["witnesses"]:
        if set(witness) != {
            "case_id",
            "capture_turn",
            "action_count",
            "garrison_city_attacks",
            "replay_digest",
            "actions",
        }:
            raise ValueError("defended witness has missing or unknown fields")
        case = by_id[witness["case_id"]]
        game = Game(case.spec, seed=case.policy_seed)
        defender = ScriptedDefender(case.policy_seed)
        saved = tuple(decode_action(row) for row in witness["actions"])
        index = 0
        garrison_city_attacks = 0
        while index < len(saved):
            if game.state.active_owner != Owner.ATTACKER:
                raise ValueError("witness omitted a scripted defender phase")
            garrison_id = game.state.unit_at(game.state.cities.view(0).position)
            if (
                isinstance(saved[index], MeleeAttack)
                and saved[index].target_kind == TargetKind.CITY
                and garrison_id is not None
                and game.state.units.view(garrison_id).owner == Owner.DEFENDER
            ):
                garrison_city_attacks += 1
            game.apply(saved[index])
            index += 1
            if game.state.active_owner == Owner.DEFENDER and game.state.outcome is None:
                phase = defender.run_phase(game)
                if saved[index : index + len(phase.actions)] != phase.actions:
                    raise ValueError("witness defender actions differ from its policy")
                index += len(phase.actions)
        record = record_game(game)
        if (
            game.state.outcome != Outcome.CITY_CAPTURED
            or game.state.turn != witness["capture_turn"]
            or len(saved) != witness["action_count"]
            or garrison_city_attacks != witness["garrison_city_attacks"]
            or game.actions != saved
            or record.digest != witness["replay_digest"]
        ):
            raise ValueError("defended witness does not reproduce city capture")


def regression_manifest(ea08_suite: EA08Suite, defended_digest: str) -> dict:
    payload = {
        "version": SUITE_VERSION,
        "defended_suite_digest": defended_digest,
        "ea08_suite_digest": ea08_suite.digest,
        "ea08_suite_path": str(ea08_suite.path),
        "mixture": MIXTURE,
        "canonical": "initial-siege",
        "ea08_ids": {
            split: [case.scenario_id for case in ea08_suite.for_split(split)]
            for split in SPLITS
        },
    }
    payload["digest"] = _digest(payload)
    return payload


def save_suite(
    directory: str | Path,
    payload: dict,
    witnesses: dict,
    audit: dict,
    regression: dict,
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for name, value in (
        ("suite.json", payload),
        ("witnesses.json", witnesses),
        ("audit.json", audit),
        ("regression.json", regression),
    ):
        (directory / name).write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n"
        )
    return directory


def load_suite(path: str | Path) -> tuple[dict, tuple[DefendedCase, ...]]:
    payload = json.loads(Path(path).read_text())
    return payload, validate_suite(payload)


@dataclass(frozen=True, slots=True)
class DefendedSuite:
    path: Path
    digest: str
    cases: tuple[DefendedCase, ...]

    @classmethod
    def load(cls, path: str | Path, *, verify: bool = True) -> "DefendedSuite":
        path = Path(path).resolve()
        payload, cases = load_suite(path)
        if verify:
            witness_path = path.with_name("witnesses.json")
            verify_witnesses(payload, cases, json.loads(witness_path.read_text()))
        return cls(path, payload["digest"], cases)

    def for_split(self, split: str) -> tuple[DefendedCase, ...]:
        if split not in SPLITS:
            raise ValueError("unknown defended split")
        return tuple(case for case in self.cases if case.split == split)

    def find(self, case_id: str, split: str) -> DefendedCase:
        if type(case_id) is not str:
            raise ValueError("case ID must be a string")
        for case in self.for_split(split):
            if case.case_id == case_id:
                return case
        raise ValueError("case is absent from the selected defended split")


def verify_regression_manifest(
    path: str | Path, defended: DefendedSuite, ea08: EA08Suite
) -> dict:
    manifest = json.loads(Path(path).read_text())
    if manifest != regression_manifest(ea08, defended.digest):
        raise ValueError("D07 regression manifest differs from the frozen suites")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ea08-suite", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    ea08_suite = EA08Suite.load(args.ea08_suite)
    payload, witnesses, audit = generate_suite(seed=args.seed)
    regression = regression_manifest(ea08_suite, payload["digest"])
    save_suite(args.output, payload, witnesses, audit, regression)
    print(json.dumps({"output": str(args.output), **audit}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
