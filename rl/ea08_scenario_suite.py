"""Generate and verify the plains-only EA08 variable-size scenario suite."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import random
from collections import Counter
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from statistics import fmean

from engine.actions import EndTurn, MeleeAttack, Move, RangedAttack
from engine.combat import compute_damage, round_damage
from engine.game import Game
from engine.map import hex_distance
from engine.scenarios import CityPlacement, ScenarioSpec, UnitPlacement
from engine.types import Feature, Outcome, Owner, TargetKind, Terrain, UnitKind
from replay.codec import canonical_json, decode_action, encode_action
from replay.record import record_game

FAMILY = "ea08-variable-plain"
FAMILY_VERSION = 1
SUITE_SCHEMA_VERSION = 1
GENERATOR_VERSION = 1
CONTROLLER_VERSION = 1
WITNESS_SCHEMA_VERSION = 1
DEFAULT_SEED = 20261020
MAX_GENERATION_ATTEMPTS = 200
MAX_SEARCH_EXPANSIONS = 100_000
MAX_WITNESS_ACTIONS = 1_000

SPLITS = ("train", "validation", "test")
CATEGORIES = (
    "training",
    "layout_generalization",
    "size_interpolation",
    "board_extrapolation",
    "roster_extrapolation",
    "joint_extrapolation",
)

TRAIN_SHAPES = (
    (5, 5),
    (5, 6),
    (6, 5),
    (6, 6),
    (6, 7),
    (7, 6),
    (7, 7),
    (7, 8),
    (8, 7),
    (8, 8),
)
INTERPOLATION_SHAPES = ((5, 7), (7, 5), (6, 8), (8, 6))


class FeasibilityError(RuntimeError):
    """The bounded EA08 reference controller did not verify a capture."""


@dataclass(frozen=True, slots=True)
class CaseRequest:
    split: str
    category: str
    width: int
    height: int
    unit_count: int

    def __post_init__(self) -> None:
        if any(
            type(value) is not int
            for value in (self.width, self.height, self.unit_count)
        ):
            raise ValueError("EA08 dimensions and roster size must be integers")
        if self.split not in SPLITS or self.category not in CATEGORIES:
            raise ValueError("invalid EA08 split or category")
        if not 4 <= self.width <= 12 or not 4 <= self.height <= 12:
            raise ValueError("EA08 boards must be between 4 and 12 in each dimension")
        if not 2 <= self.unit_count <= 20:
            raise ValueError("EA08 attacker rosters must contain 2..20 units")
        valid_design = (
            (
                self.split == "train"
                and self.category == "training"
                and (self.width, self.height) in TRAIN_SHAPES
                and self.unit_count <= 6
            )
            or (
                self.split == "validation"
                and self.category == "layout_generalization"
                and (self.width, self.height) in TRAIN_SHAPES
                and self.unit_count <= 6
            )
            or (
                self.split == "validation"
                and self.category == "size_interpolation"
                and (self.width, self.height) in INTERPOLATION_SHAPES
                and self.unit_count <= 6
            )
            or (
                self.split == "test"
                and self.category == "board_extrapolation"
                and self.width == self.height
                and self.width in (9, 10, 12)
                and self.unit_count <= 6
            )
            or (
                self.split == "test"
                and self.category == "roster_extrapolation"
                and (self.width, self.height) in ((6, 6), (8, 8))
                and self.unit_count in (8, 10)
            )
            or (
                self.split == "test"
                and self.category == "joint_extrapolation"
                and self.width == self.height
                and self.width in (9, 10, 12)
                and self.unit_count in (8, 12, 20)
            )
        )
        if not valid_design:
            raise ValueError("EA08 request is outside the frozen factorial design")


DEFAULT_REQUESTS = (
    tuple(
        CaseRequest("train", "training", width, height, units)
        for width, height in TRAIN_SHAPES
        for units in range(2, 7)
    )
    + tuple(
        CaseRequest("validation", "layout_generalization", width, height, units)
        for (width, height), units in zip(
            TRAIN_SHAPES, (2, 3, 4, 5, 6, 2, 3, 4, 5, 6), strict=True
        )
    )
    + tuple(
        CaseRequest("validation", "size_interpolation", width, height, units)
        for width, height in INTERPOLATION_SHAPES
        for units in (2, 4, 6)
    )
    + tuple(
        CaseRequest("test", "board_extrapolation", size, size, units)
        for size in (9, 10, 12)
        for units in (3, 6)
    )
    + tuple(
        CaseRequest("test", "roster_extrapolation", size, size, units)
        for size in (6, 8)
        for units in (8, 10)
    )
    + tuple(
        CaseRequest("test", "joint_extrapolation", size, size, units)
        for size in (9, 10, 12)
        for units in (8, 12, 20)
    )
)


@dataclass(frozen=True, slots=True)
class EA08Scenario:
    scenario_id: str
    split: str
    category: str
    width: int
    height: int
    city: tuple[int, int]
    units: tuple[tuple[UnitKind, tuple[int, int]], ...]
    turn_limit: int = 20

    def __post_init__(self) -> None:
        CaseRequest(self.split, self.category, self.width, self.height, len(self.units))
        coordinates = [self.city, *(position for _, position in self.units)]
        if len(coordinates) != len(set(coordinates)):
            raise ValueError("EA08 scenario entities must occupy distinct tiles")
        if any(
            not (0 <= row < self.height and 0 <= col < self.width)
            for row, col in coordinates
        ):
            raise ValueError("EA08 scenario coordinate is outside the board")
        kinds = tuple(kind for kind, _ in self.units)
        if UnitKind.WARRIOR not in kinds or not any(
            kind in (UnitKind.SLINGER, UnitKind.ARCHER) for kind in kinds
        ):
            raise ValueError("EA08 scenario requires a warrior and a ranged unit")
        if type(self.turn_limit) is not int or self.turn_limit <= 0:
            raise ValueError("EA08 turn limit must be positive")
        if self.scenario_id != _scenario_id(self.identity):
            raise ValueError("EA08 scenario ID does not match its content")

    @property
    def identity(self) -> dict:
        return {
            "split": self.split,
            "category": self.category,
            "width": self.width,
            "height": self.height,
            "city": list(self.city),
            "units": [
                {"kind": int(kind), "position": list(position)}
                for kind, position in self.units
            ],
            "turn_limit": self.turn_limit,
        }

    def to_dict(self) -> dict:
        return {"scenario_id": self.scenario_id, **self.identity}

    def scenario(self) -> ScenarioSpec:
        terrain = ((int(Terrain.PLAINS),) * self.width,) * self.height
        features = ((int(Feature.NONE),) * self.width,) * self.height
        return ScenarioSpec(
            name=self.scenario_id,
            version=FAMILY_VERSION,
            width=self.width,
            height=self.height,
            units=tuple(
                UnitPlacement(Owner.ATTACKER, kind, position)
                for kind, position in self.units
            ),
            cities=(CityPlacement(Owner.DEFENDER, self.city),),
            turn_limit=self.turn_limit,
            terrain=terrain,
            features=features,
        )


def _scenario_id(identity: dict) -> str:
    digest = hashlib.sha256(canonical_json(identity).encode()).hexdigest()[:12]
    return (
        f"ea08-{identity['split']}-{identity['category']}-"
        f"{identity['width']}x{identity['height']}-"
        f"u{len(identity['units'])}-{digest}"
    )


def _roster(unit_count: int, variant: int) -> tuple[UnitKind, ...]:
    if unit_count == 2:
        return (UnitKind.WARRIOR, UnitKind.ARCHER)
    if unit_count == 3:
        return (
            (UnitKind.WARRIOR, UnitKind.WARRIOR, UnitKind.SLINGER)
            if variant % 2 == 0
            else (UnitKind.WARRIOR, UnitKind.WARRIOR, UnitKind.ARCHER)
        )
    result = [UnitKind.WARRIOR, UnitKind.ARCHER]
    cycle = (UnitKind.WARRIOR, UnitKind.SLINGER, UnitKind.ARCHER)
    result.extend(
        cycle[(variant + index) % len(cycle)] for index in range(unit_count - 2)
    )
    return tuple(result)


def _candidate(request: CaseRequest, rng: random.Random, variant: int) -> EA08Scenario:
    coordinates = [
        (row, col) for row in range(request.height) for col in range(request.width)
    ]
    city = rng.choice(coordinates)
    eligible = [point for point in coordinates if hex_distance(point, city) >= 2]
    if len(eligible) < request.unit_count:
        raise FeasibilityError("board has too few nontrivial attacker starts")
    selected = rng.sample(eligible, request.unit_count)
    units = tuple(
        sorted(
            zip(_roster(request.unit_count, variant), selected, strict=True),
            key=lambda item: (int(item[0]), item[1]),
        )
    )
    identity = {
        "split": request.split,
        "category": request.category,
        "width": request.width,
        "height": request.height,
        "city": list(city),
        "units": [
            {"kind": int(kind), "position": list(position)} for kind, position in units
        ],
        "turn_limit": 20,
    }
    return EA08Scenario(
        scenario_id=_scenario_id(identity),
        split=request.split,
        category=request.category,
        width=request.width,
        height=request.height,
        city=city,
        units=units,
    )


def _route_pair(
    scenario: ScenarioSpec,
    warrior_id: int,
    ranged_id: int,
    *,
    max_expansions: int,
) -> tuple[Move, ...]:
    board = scenario.build_state(seed=0).map
    city = scenario.cities[0].position
    positions = tuple(unit.position for unit in scenario.units)
    attack_range = scenario.rules.unit(scenario.units[ranged_id].kind).attack_range
    start = positions[warrior_id], positions[ranged_id]
    blockers = {
        position
        for index, position in enumerate(positions)
        if index not in (warrior_id, ranged_id)
    }

    def goal(state: tuple[tuple[int, int], tuple[int, int]]) -> bool:
        return (
            hex_distance(state[0], city) == 1
            and 1 <= hex_distance(state[1], city) <= attack_range
        )

    def heuristic(state: tuple[tuple[int, int], tuple[int, int]]) -> int:
        return max(0, hex_distance(state[0], city) - 1) + max(
            0, hex_distance(state[1], city) - attack_range
        )

    frontier = [(heuristic(start), 0, 0, start)]
    serial = count(1)
    distances = {start: 0}
    parents: dict[tuple, tuple[tuple, Move]] = {}
    expanded = 0
    while frontier and expanded < max_expansions:
        _, steps, _, state = heapq.heappop(frontier)
        if steps != distances[state]:
            continue
        if goal(state):
            result = []
            while state != start:
                previous, action = parents[state]
                result.append(action)
                state = previous
            return tuple(reversed(result))
        expanded += 1
        for slot, unit_id in enumerate((warrior_id, ranged_id)):
            source = state[slot]
            for destination in sorted(
                board.get_neighbors(*source),
                key=lambda point: (hex_distance(point, city), point),
            ):
                if (
                    destination == city
                    or destination in blockers
                    or destination in state
                ):
                    continue
                successor = list(state)
                successor[slot] = destination
                successor = tuple(successor)
                next_steps = steps + 1
                if next_steps >= distances.get(successor, 10**9):
                    continue
                distances[successor] = next_steps
                parents[successor] = state, Move(unit_id, destination)
                heapq.heappush(
                    frontier,
                    (
                        next_steps + heuristic(successor),
                        next_steps,
                        next(serial),
                        successor,
                    ),
                )
    raise FeasibilityError(f"joint route exceeded {expanded} expansions")


def verify_scenario_win(
    scenario: ScenarioSpec,
    *,
    max_expansions: int = MAX_SEARCH_EXPANSIONS,
    max_actions: int = MAX_WITNESS_ACTIONS,
) -> Game:
    """Find one deterministic route and verify capture through the real engine."""
    if type(max_expansions) is not int or max_expansions <= 0:
        raise ValueError("max_expansions must be a positive integer")
    if type(max_actions) is not int or max_actions <= 0:
        raise ValueError("max_actions must be a positive integer")
    warriors = [
        index
        for index, unit in enumerate(scenario.units)
        if unit.kind == UnitKind.WARRIOR
    ]
    ranged = sorted(
        (
            index
            for index, unit in enumerate(scenario.units)
            if scenario.rules.unit(unit.kind).attack_range > 0
        ),
        key=lambda index: (
            -scenario.rules.unit(scenario.units[index].kind).ranged_strength,
            index,
        ),
    )
    route = None
    selected = None
    failures = []
    for ranged_id in ranged:
        for warrior_id in warriors:
            try:
                route = _route_pair(
                    scenario,
                    warrior_id,
                    ranged_id,
                    max_expansions=max_expansions,
                )
                selected = warrior_id, ranged_id
                break
            except FeasibilityError as error:
                failures.append(str(error))
        if route is not None:
            break
    if route is None or selected is None:
        raise FeasibilityError(f"no attacker pair could route: {failures[-1:]}")

    warrior_id, ranged_id = selected
    game = Game(scenario, seed=0)
    for action in route:
        while action not in game.legal_actions():
            unit = game.state.units.view(action.unit_id)
            if unit.movement_remaining > 0 or len(game.actions) >= max_actions:
                raise FeasibilityError("planned route became illegal")
            game.apply(EndTurn(Owner.ATTACKER))
        if len(game.actions) >= max_actions or game.state.outcome is not None:
            raise FeasibilityError("route exceeded the episode limit")
        game.apply(action)

    warrior = game.state.units.view(warrior_id)
    warrior_damage = round_damage(
        compute_damage(
            game.state.rules.unit(warrior.kind).melee_strength,
            game.state.rules.city_strength,
            rules=game.state.rules,
        )[0]
    )
    finisher = MeleeAttack(warrior_id, TargetKind.CITY, 0)
    shot = RangedAttack(ranged_id, TargetKind.CITY, 0)
    while game.state.outcome is None and len(game.actions) < max_actions:
        legal = game.legal_actions()
        city_hp = game.state.cities.view(0).hp
        if city_hp <= warrior_damage and finisher in legal:
            game.apply(finisher)
        elif shot in legal:
            game.apply(shot)
        else:
            end_turn = EndTurn(Owner.ATTACKER)
            if end_turn not in legal:
                raise FeasibilityError("controller has no legal continuation")
            game.apply(end_turn)
    if game.state.outcome != Outcome.CITY_CAPTURED:
        raise FeasibilityError(
            f"controller ended with {game.state.outcome} after {len(game.actions)} actions"
        )
    return game


def _case_from_dict(value: object) -> EA08Scenario:
    fields = {
        "scenario_id",
        "split",
        "category",
        "width",
        "height",
        "city",
        "units",
        "turn_limit",
    }
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("EA08 scenario has missing or unknown fields")
    if type(value["city"]) is not list or len(value["city"]) != 2:
        raise ValueError("EA08 city must be a coordinate array")
    if type(value["units"]) is not list:
        raise ValueError("EA08 units must be an array")
    units = []
    for row in value["units"]:
        if not isinstance(row, dict) or set(row) != {"kind", "position"}:
            raise ValueError("EA08 unit has missing or unknown fields")
        if type(row["position"]) is not list or len(row["position"]) != 2:
            raise ValueError("EA08 unit position must be a coordinate array")
        try:
            kind = UnitKind(row["kind"])
        except (TypeError, ValueError) as error:
            raise ValueError("EA08 unit kind is invalid") from error
        units.append((kind, tuple(row["position"])))
    try:
        return EA08Scenario(
            scenario_id=value["scenario_id"],
            split=value["split"],
            category=value["category"],
            width=value["width"],
            height=value["height"],
            city=tuple(value["city"]),
            units=tuple(units),
            turn_limit=value["turn_limit"],
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid EA08 scenario: {error}") from error


def suite_digest(payload: dict) -> str:
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def validate_suite(payload: object) -> tuple[EA08Scenario, ...]:
    fields = {
        "schema_version",
        "family",
        "family_version",
        "generator_version",
        "generator_seed",
        "sizes",
        "scenarios",
        "digest",
    }
    if not isinstance(payload, dict) or set(payload) != fields:
        raise ValueError("EA08 suite has missing or unknown fields")
    if (
        payload["schema_version"] != SUITE_SCHEMA_VERSION
        or payload["family"] != FAMILY
        or payload["family_version"] != FAMILY_VERSION
        or payload["generator_version"] != GENERATOR_VERSION
        or type(payload["generator_seed"]) is not int
        or payload["generator_seed"] < 0
    ):
        raise ValueError("EA08 suite contract is unsupported")
    if not isinstance(payload["sizes"], dict) or set(payload["sizes"]) != set(SPLITS):
        raise ValueError("EA08 suite sizes must cover train, validation, and test")
    expected = suite_digest({key: payload[key] for key in fields - {"digest"}})
    if payload["digest"] != expected:
        raise ValueError("EA08 suite digest does not match its content")
    if type(payload["scenarios"]) is not list:
        raise ValueError("EA08 suite scenarios must be an array")
    scenarios = tuple(_case_from_dict(row) for row in payload["scenarios"])
    if len({row.scenario_id for row in scenarios}) != len(scenarios):
        raise ValueError("EA08 suite repeats a scenario identity")
    identities = [canonical_json(row.identity) for row in scenarios]
    if len(set(identities)) != len(identities):
        raise ValueError("EA08 suite repeats scenario content")
    actual_sizes = Counter(row.split for row in scenarios)
    if any(actual_sizes[split] != payload["sizes"][split] for split in SPLITS):
        raise ValueError("EA08 suite split size differs from its manifest")
    return scenarios


def _reject_duplicates(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_suite(path: str | Path) -> tuple[dict, tuple[EA08Scenario, ...]]:
    payload = json.loads(Path(path).read_text(), object_pairs_hook=_reject_duplicates)
    return payload, validate_suite(payload)


def verify_witnesses(
    payload: dict, scenarios: tuple[EA08Scenario, ...], witnesses: object
) -> dict:
    if not isinstance(witnesses, dict) or set(witnesses) != {
        "schema_version",
        "suite_digest",
        "controller_version",
        "witnesses",
    }:
        raise ValueError("EA08 witness file has missing or unknown fields")
    if (
        witnesses["schema_version"] != WITNESS_SCHEMA_VERSION
        or witnesses["suite_digest"] != payload["digest"]
        or witnesses["controller_version"] != CONTROLLER_VERSION
        or type(witnesses["witnesses"]) is not list
    ):
        raise ValueError("EA08 witness file does not match the suite")
    by_id = {row.scenario_id: row for row in scenarios}
    if len(witnesses["witnesses"]) != len(scenarios):
        raise ValueError("EA08 witness count differs from the suite")
    witness_ids = [row.get("scenario_id") for row in witnesses["witnesses"]]
    if len(set(witness_ids)) != len(witness_ids) or set(witness_ids) != set(by_id):
        raise ValueError("EA08 witness identities differ from the suite")
    for witness in witnesses["witnesses"]:
        expected_fields = {
            "scenario_id",
            "capture_turn",
            "action_count",
            "replay_digest",
            "actions",
        }
        if not isinstance(witness, dict) or set(witness) != expected_fields:
            raise ValueError("EA08 witness has missing or unknown fields")
        try:
            scenario = by_id[witness["scenario_id"]]
        except KeyError as error:
            raise ValueError("EA08 witness names an unknown scenario") from error
        game = Game(scenario.scenario(), seed=0)
        if type(witness["actions"]) is not list:
            raise ValueError("EA08 witness actions must be an array")
        for action in witness["actions"]:
            game.apply(decode_action(action))
        record = record_game(game)
        if (
            game.state.outcome != Outcome.CITY_CAPTURED
            or game.state.turn != witness["capture_turn"]
            or len(game.actions) != witness["action_count"]
            or record.digest != witness["replay_digest"]
        ):
            raise ValueError("EA08 witness does not reproduce its capture")
    return witnesses


def generate_suite(
    *,
    seed: int = DEFAULT_SEED,
    requests: tuple[CaseRequest, ...] = DEFAULT_REQUESTS,
) -> tuple[dict, dict, dict]:
    """Generate deterministic, nonoverlapping scenarios with capture witnesses."""
    if type(seed) is not int or seed < 0:
        raise ValueError("generator seed must be a nonnegative integer")
    if type(requests) is not tuple or not requests:
        raise ValueError("EA08 requests must be a nonempty tuple")
    rng = random.Random(seed)
    scenarios = []
    witness_rows = []
    attempts = 0
    rejected: Counter[str] = Counter()
    used: set[str] = set()
    for request_index, request in enumerate(requests):
        if not isinstance(request, CaseRequest):
            raise ValueError("EA08 requests must contain CaseRequest values")
        accepted = None
        for attempt in range(MAX_GENERATION_ATTEMPTS):
            attempts += 1
            try:
                candidate = _candidate(request, rng, request_index + attempt)
                identity = canonical_json(candidate.identity)
                if identity in used:
                    rejected["duplicate scenario"] += 1
                    continue
                game = verify_scenario_win(candidate.scenario())
                accepted = candidate, game
                used.add(identity)
                break
            except FeasibilityError as error:
                rejected[str(error)] += 1
        if accepted is None:
            raise RuntimeError(
                f"could not verify {request} after {MAX_GENERATION_ATTEMPTS} attempts"
            )
        candidate, game = accepted
        record = record_game(game)
        scenarios.append(candidate)
        witness_rows.append(
            {
                "scenario_id": candidate.scenario_id,
                "capture_turn": game.state.turn,
                "action_count": len(game.actions),
                "replay_digest": record.digest,
                "actions": [encode_action(action) for action in game.actions],
            }
        )

    sizes = {split: sum(row.split == split for row in scenarios) for split in SPLITS}
    payload = {
        "schema_version": SUITE_SCHEMA_VERSION,
        "family": FAMILY,
        "family_version": FAMILY_VERSION,
        "generator_version": GENERATOR_VERSION,
        "generator_seed": seed,
        "sizes": sizes,
        "scenarios": [row.to_dict() for row in scenarios],
    }
    payload["digest"] = suite_digest(payload)
    validated = validate_suite(payload)
    witnesses = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "suite_digest": payload["digest"],
        "controller_version": CONTROLLER_VERSION,
        "witnesses": witness_rows,
    }
    verify_witnesses(payload, validated, witnesses)
    actions = [row["action_count"] for row in witness_rows]
    turns = [row["capture_turn"] for row in witness_rows]
    audit = {
        "suite_digest": payload["digest"],
        "generator_seed": seed,
        "generator_version": GENERATOR_VERSION,
        "controller_version": CONTROLLER_VERSION,
        "requests": len(requests),
        "candidate_attempts": attempts,
        "rejected_candidates": sum(rejected.values()),
        "rejection_reasons": dict(rejected),
        "by_split": dict(Counter(row.split for row in scenarios)),
        "by_category": dict(Counter(row.category for row in scenarios)),
        "by_board": dict(Counter(f"{row.width}x{row.height}" for row in scenarios)),
        "by_roster_size": dict(Counter(str(len(row.units)) for row in scenarios)),
        "witness_capture_turn": {
            "minimum": min(turns),
            "mean": fmean(turns),
            "maximum": max(turns),
        },
        "witness_action_count": {
            "minimum": min(actions),
            "mean": fmean(actions),
            "maximum": max(actions),
        },
    }
    return payload, witnesses, audit


def save_proposal(
    directory: str | Path, payload: dict, witnesses: dict, audit: dict
) -> Path:
    """Write a new ignored proposal directory without overwriting prior output."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for name, value in (
        ("suite.json", payload),
        ("witnesses.json", witnesses),
        ("audit.json", audit),
    ):
        (directory / name).write_text(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    lines = [
        "# EA08 variable-size plains suite audit",
        "",
        f"Suite digest: `{payload['digest']}`",
        f"Generator seed/version: {payload['generator_seed']} / {GENERATOR_VERSION}",
        f"Controller version: {CONTROLLER_VERSION}",
        f"Scenarios: {len(payload['scenarios'])}; attempts: {audit['candidate_attempts']}; rejected: {audit['rejected_candidates']}.",
        "",
        "| Split | Count |",
        "| --- | ---: |",
        *(f"| {split} | {audit['by_split'].get(split, 0)} |" for split in SPLITS),
        "",
        "| Category | Count |",
        "| --- | ---: |",
        *(
            f"| {category} | {audit['by_category'].get(category, 0)} |"
            for category in CATEGORIES
            if audit["by_category"].get(category, 0)
        ),
        "",
        "Every scenario is plains-only, contains one passive defender city, and has an engine-replayed capture witness. Witness actions are audit data and must not be supplied to the learner.",
        "",
        f"Witness capture turn min/mean/max: {audit['witness_capture_turn']['minimum']} / {audit['witness_capture_turn']['mean']:.2f} / {audit['witness_capture_turn']['maximum']}.",
        f"Witness action count min/mean/max: {audit['witness_action_count']['minimum']} / {audit['witness_action_count']['mean']:.2f} / {audit['witness_action_count']['maximum']}.",
    ]
    (directory / "audit.md").write_text("\n".join(lines) + "\n")
    return directory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the EA08 variable-size plains scenario suite"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument(
        "--verify",
        type=Path,
        metavar="SUITE_JSON",
        help="validate an existing suite and its sibling witnesses.json",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    try:
        if args.verify is not None:
            payload, scenarios = load_suite(args.verify)
            witness_path = args.verify.parent / "witnesses.json"
            witnesses = json.loads(
                witness_path.read_text(), object_pairs_hook=_reject_duplicates
            )
            verify_witnesses(payload, scenarios, witnesses)
            print(
                json.dumps(
                    {
                        "suite": str(args.verify),
                        "suite_digest": payload["digest"],
                        "scenarios": len(scenarios),
                        "sizes": payload["sizes"],
                        "witnesses_verified": len(witnesses["witnesses"]),
                    },
                    indent=2,
                )
            )
            return 0
        payload, witnesses, audit = generate_suite(seed=args.seed)
        output = save_proposal(args.output, payload, witnesses, audit)
        print(
            json.dumps(
                {
                    "output": str(output),
                    "suite_digest": payload["digest"],
                    "scenarios": len(payload["scenarios"]),
                    "sizes": payload["sizes"],
                    "candidate_attempts": audit["candidate_attempts"],
                    "rejected_candidates": audit["rejected_candidates"],
                },
                indent=2,
            )
        )
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"EA08 suite error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
