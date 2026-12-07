"""Seeded, versioned open and terrain layouts for general-combat training."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass, replace
from pathlib import Path

from engine.actions import EndTurn
from engine.game import Game
from engine.map import HexMap, hex_distance
from engine.matches import MatchSpec, ObjectiveKind, TeamObjective
from engine.scenarios import CityPlacement, UnitPlacement
from engine.types import Coordinate, Owner, Terrain, UnitKind
from replay.codec import canonical_json
from rl.entity_observation import build_entity_candidate_snapshot

GENERATOR_VERSION = 1
TERRAIN_GENERATOR_VERSION = 2
TERRAIN_PROFILES = ("hills", "mountains", "rivers", "mixed")
FAMILIES = (
    "elimination_3v3",
    "elimination_3v2",
    "pursuit_3v1",
    "siege",
    "city_race",
)
PURSUIT_FAMILY = "pursuit_3v2"
SUPPORTED_FAMILIES = (*FAMILIES, PURSUIT_FAMILY)
PURSUIT_BANK_VERSION = 3
DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "training_resources/general_combat/generator-v1.json"
)
DEFAULT_BANK = DEFAULT_CONFIG.with_name("validation-bank-v1.json")
TERRAIN_CONFIG = DEFAULT_CONFIG.with_name("generator-terrain-v2.json")
TERRAIN_BANK = DEFAULT_CONFIG.with_name("terrain-validation-bank-v2.json")
PURSUIT_BANK = DEFAULT_CONFIG.with_name("pursuit-3v2-validation-bank-v3.json")


@dataclass(frozen=True, slots=True)
class GeneratorConfig:
    version: int
    bank_seed: int
    layouts_per_family: int
    shapes: tuple[tuple[int, int], ...]
    max_attempts: int
    terrain_profiles: tuple[str, ...] = ()

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CONFIG) -> GeneratorConfig:
        data = json.loads(Path(path).read_text())
        required = {
            "version",
            "bank_seed",
            "layouts_per_family",
            "shapes",
            "max_attempts",
        }
        if not required <= set(data) or set(data) - required - {"terrain_profiles"}:
            raise ValueError("generator config fields differ from its schema")
        result = cls(
            data["version"],
            data["bank_seed"],
            data["layouts_per_family"],
            tuple(tuple(shape) for shape in data["shapes"]),
            data["max_attempts"],
            tuple(data.get("terrain_profiles", ())),
        )
        if (
            result.version not in (GENERATOR_VERSION, TERRAIN_GENERATOR_VERSION)
            or (result.version == GENERATOR_VERSION and result.terrain_profiles)
            or (
                result.version == TERRAIN_GENERATOR_VERSION
                and (
                    len(result.terrain_profiles) != len(TERRAIN_PROFILES)
                    or set(result.terrain_profiles) != set(TERRAIN_PROFILES)
                )
            )
            or type(result.bank_seed) is not int
            or result.bank_seed < 0
            or type(result.layouts_per_family) is not int
            or result.layouts_per_family < 1
            or type(result.max_attempts) is not int
            or result.max_attempts < 1
            or not result.shapes
            or any(
                len(shape) != 2
                or any(
                    type(value) is not int or not 6 <= value <= 10 for value in shape
                )
                for shape in result.shapes
            )
        ):
            raise ValueError("invalid general-combat generator configuration")
        return result


@dataclass(frozen=True, slots=True)
class MatchCase:
    case_id: str
    family: str
    split: str
    seed: int
    fingerprint: str
    minimum_start_distance: int
    force_ratio: str
    spec: MatchSpec
    terrain_profile: str = "open"


def _seed(*parts: object) -> int:
    return int.from_bytes(
        hashlib.sha256(": ".join(map(str, parts)).encode()).digest()[:8], "big"
    )


def _all_positions(width: int, height: int) -> list[Coordinate]:
    return [(row, col) for row in range(height) for col in range(width)]


def _interior(width: int, height: int) -> list[Coordinate]:
    return [(row, col) for row in range(1, height - 1) for col in range(1, width - 1)]


def _two_anchors(
    candidates_a: list[Coordinate], candidates_b: list[Coordinate], rng: random.Random
) -> tuple[Coordinate, Coordinate]:
    pairs = [
        (a, b)
        for a in candidates_a
        for b in candidates_b
        if 3 <= hex_distance(a, b) <= 6
    ]
    if not pairs:
        raise ValueError("no separated anchors on requested board")
    return rng.choice(pairs)


def _cluster(
    anchor: Coordinate,
    count: int,
    available: set[Coordinate],
    rng: random.Random,
    *,
    max_radius: int = 2,
) -> tuple[Coordinate, ...]:
    choices = [
        position
        for position in available
        if hex_distance(anchor, position) <= max_radius
    ]
    if len(choices) < count:
        raise ValueError("insufficient local unit tiles")
    # Perturb positions without turning a cluster into a fixed orientation.
    rng.shuffle(choices)
    selected = tuple(choices[:count])
    available.difference_update(selected)
    return selected


def _terrainize(spec: MatchSpec, rng: random.Random, profile: str) -> MatchSpec:
    """Add Step-2-density terrain while keeping all starting tiles passable."""
    if profile not in TERRAIN_PROFILES:
        raise ValueError("unknown general-combat terrain profile")
    protected = {unit.position for unit in spec.units} | {
        city.position for city in spec.cities
    }
    available = [
        point
        for point in _all_positions(spec.width, spec.height)
        if point not in protected
    ]
    attackers = [unit.position for unit in spec.units if unit.owner == Owner.ATTACKER]
    defenders = [unit.position for unit in spec.units if unit.owner == Owner.DEFENDER]

    def conflict_distance(point: Coordinate) -> int:
        return min(hex_distance(point, a) for a in attackers) + min(
            hex_distance(point, b) for b in defenders
        )

    near_conflict = sorted(
        available, key=lambda point: (conflict_distance(point), point)
    )[: max(6, len(available) // 3)]
    area_scale = spec.width * spec.height / 36

    def count(low: int, high: int) -> int:
        return max(1, round(rng.randint(low, high) * area_scale))

    hill_count = (
        count(4, 8) if profile == "hills" else count(2, 5) if profile == "mixed" else 0
    )
    mountain_count = (
        count(2, 5)
        if profile == "mountains"
        else count(1, 3)
        if profile == "mixed"
        else 0
    )
    river_count = (
        count(3, 6) if profile == "rivers" else count(2, 5) if profile == "mixed" else 0
    )
    hills: set[Coordinate] = set()
    mountains: set[Coordinate] = set()
    if hill_count:
        hills.add(rng.choice(near_conflict))
        hills.update(
            rng.sample(
                [point for point in available if point not in hills], hill_count - 1
            )
        )
    if mountain_count:
        candidates = [point for point in near_conflict if point not in hills]
        mountains.add(rng.choice(candidates))
        mountains.update(
            rng.sample(
                [point for point in available if point not in hills | mountains],
                mountain_count - 1,
            )
        )
    terrain = [[int(Terrain.PLAINS)] * spec.width for _ in range(spec.height)]
    for row, col in hills:
        terrain[row][col] = int(Terrain.HILLS)
    for row, col in mountains:
        terrain[row][col] = int(Terrain.MOUNTAINS)
    matrix = tuple(tuple(row) for row in terrain)
    rivers: tuple[tuple[Coordinate, Coordinate], ...] = ()
    if river_count:
        board = HexMap(spec.width, spec.height, terrain=matrix)
        edges = sorted(
            {
                tuple(sorted((source, target)))
                for source in _all_positions(spec.width, spec.height)
                if board.is_passable(source)
                for target in board.get_neighbors(*source)
                if board.is_passable(target)
            }
        )
        seed_edges = sorted(
            edges,
            key=lambda edge: (
                conflict_distance(edge[0]) + conflict_distance(edge[1]),
                edge,
            ),
        )[: max(6, len(edges) // 3)]
        chosen = {rng.choice(seed_edges)}
        vertices = set(next(iter(chosen)))
        while len(chosen) < river_count:
            options = [
                edge
                for edge in edges
                if edge not in chosen and (edge[0] in vertices or edge[1] in vertices)
            ]
            if not options:
                raise ValueError("cannot extend general-combat river")
            edge = rng.choice(options)
            chosen.add(edge)
            vertices.update(edge)
        rivers = tuple(sorted(chosen))
    return replace(spec, terrain=matrix, rivers=rivers)


def layout_fingerprint(spec: MatchSpec) -> str:
    """Ignore name and initiative so the same geometry cannot cross splits."""
    payload = {
        "width": spec.width,
        "height": spec.height,
        "units": sorted(
            (int(unit.owner), int(unit.kind), *unit.position, unit.hp)
            for unit in spec.units
        ),
        "cities": sorted(
            (int(city.owner), *city.position, city.hp) for city in spec.cities
        ),
        "objectives": [
            (objective.kind.value, objective.target_city_id)
            for objective in spec.objectives
        ],
        "terrain": spec.terrain,
        "features": spec.features,
        "rivers": spec.rivers,
    }
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def validation_fingerprints(cases: tuple[MatchCase, ...]) -> frozenset[str]:
    excluded = {case.fingerprint for case in cases}
    for case in cases:
        if case.family in ("elimination_3v2", PURSUIT_FAMILY):
            other = (
                ObjectiveKind.ELIMINATE
                if case.family == PURSUIT_FAMILY
                else ObjectiveKind.SURVIVE
            )
            spec = replace(
                case.spec, objectives=(case.spec.objectives[0], TeamObjective(other))
            )
            excluded.add(layout_fingerprint(spec))
    return frozenset(excluded)


def _make_spec(
    family: str, width: int, height: int, rng: random.Random, case_id: str
) -> MatchSpec:
    positions = _all_positions(width, height)
    interior = _interior(width, height)
    cities: tuple[CityPlacement, ...] = ()
    if family in ("elimination_3v3", "elimination_3v2", "pursuit_3v1", PURSUIT_FAMILY):
        a_anchor, b_anchor = _two_anchors(positions, positions, rng)
        available = set(positions)
        a_count = 3
        b_count = {
            "elimination_3v3": 3,
            "elimination_3v2": 2,
            "pursuit_3v1": 1,
            PURSUIT_FAMILY: 2,
        }[family]
        objectives = (
            TeamObjective(ObjectiveKind.ELIMINATE),
            TeamObjective(
                ObjectiveKind.SURVIVE
                if family in ("pursuit_3v1", PURSUIT_FAMILY)
                else ObjectiveKind.ELIMINATE
            ),
        )
    elif family == "siege":
        city, a_anchor = _two_anchors(interior, positions, rng)
        available = set(positions) - {city}
        b_anchor = city
        a_count, b_count = 3, 2
        cities = (CityPlacement(Owner.DEFENDER, city),)
        objectives = (
            TeamObjective(ObjectiveKind.CAPTURE_CITY, 0),
            TeamObjective(ObjectiveKind.DEFEND_CITY, 0),
        )
    elif family == "city_race":
        a_city, b_city = _two_anchors(interior, interior, rng)
        available = set(positions) - {a_city, b_city}
        a_anchor, b_anchor = a_city, b_city
        a_count = b_count = 3
        cities = (
            CityPlacement(Owner.ATTACKER, a_city),
            CityPlacement(Owner.DEFENDER, b_city),
        )
        objectives = (
            TeamObjective(ObjectiveKind.CAPTURE_CITY, 1),
            TeamObjective(ObjectiveKind.CAPTURE_CITY, 0),
        )
    else:
        raise ValueError(f"unknown general-combat family: {family}")
    a_positions = _cluster(a_anchor, a_count, available, rng)
    b_positions = _cluster(b_anchor, b_count, available, rng)
    units = tuple(
        UnitPlacement(owner, UnitKind.WARRIOR, position)
        for owner, cluster in (
            (Owner.ATTACKER, a_positions),
            (Owner.DEFENDER, b_positions),
        )
        for position in cluster
    )
    return MatchSpec(
        name=case_id,
        version=GENERATOR_VERSION,
        width=width,
        height=height,
        units=units,
        cities=cities,
        objectives=objectives,
        initiative=rng.choice(tuple(Owner)),
        turn_limit=30 if family == "city_race" else 20,
    )


def validate_case(case: MatchCase) -> None:
    spec = case.spec
    if case.family not in SUPPORTED_FAMILIES or case.fingerprint != layout_fingerprint(
        spec
    ):
        raise ValueError("case family or fingerprint differs from its layout")
    if case.family == PURSUIT_FAMILY and (
        spec.cities
        or spec.turn_limit != 20
        or tuple(sum(u.owner == owner for u in spec.units) for owner in Owner) != (3, 2)
        or tuple(obj.kind for obj in spec.objectives)
        != (ObjectiveKind.ELIMINATE, ObjectiveKind.SURVIVE)
    ):
        raise ValueError("invalid 3v2 pursuit roster or objectives")
    if any(
        not (
            0 < city.position[0] < spec.height - 1
            and 0 < city.position[1] < spec.width - 1
        )
        for city in spec.cities
    ):
        raise ValueError("objective city must be interior")
    positions = [unit.position for unit in spec.units]
    if len(positions) != len(set(positions)):
        raise ValueError("starting units overlap")
    if case.family == "pursuit_3v1" and case.minimum_start_distance < 3:
        raise ValueError("3v1 survivor must receive an initial decision")
    if any(unit.hp is not None for unit in spec.units) or any(
        city.hp is not None for city in spec.cities
    ):
        raise ValueError("general-combat starts must have full HP")
    if spec.features is not None:
        raise ValueError("general-combat terrain has no tile features yet")
    if case.terrain_profile == "open":
        if spec.version != GENERATOR_VERSION or spec.terrain is not None or spec.rivers:
            raise ValueError("v1 general-combat bank is open terrain")
    else:
        if (
            case.terrain_profile not in TERRAIN_PROFILES
            or spec.version != TERRAIN_GENERATOR_VERSION
        ):
            raise ValueError("unknown terrain profile or generator version")
        if spec.terrain is None:
            raise ValueError("terrain profile requires a terrain matrix")
        counts = {
            "hills": sum(row.count(int(Terrain.HILLS)) for row in spec.terrain),
            "mountains": sum(row.count(int(Terrain.MOUNTAINS)) for row in spec.terrain),
            "rivers": len(spec.rivers),
        }
        expected = {
            "hills": ("hills",),
            "mountains": ("mountains",),
            "rivers": ("rivers",),
            "mixed": ("hills", "mountains", "rivers"),
        }[case.terrain_profile]
        if any((counts[name] > 0) != (name in expected) for name in counts):
            raise ValueError("terrain matrix does not match its profile")
        if any(
            spec.terrain[row][col] != int(Terrain.PLAINS)
            for row, col in [
                *(unit.position for unit in spec.units),
                *(city.position for city in spec.cities),
            ]
        ):
            raise ValueError("units and cities must start on plains")
    game = Game(spec)
    if any(
        not game.state.map.is_passable(a) or not game.state.map.is_passable(b)
        for a, b in spec.rivers
    ):
        raise ValueError("river endpoints must be passable")
    if game.result is not None:
        raise ValueError("case starts terminal")
    for owner in (
        spec.initiative,
        Owner.DEFENDER if spec.initiative == Owner.ATTACKER else Owner.ATTACKER,
    ):
        decision = build_entity_candidate_snapshot(
            game, episode_identity=case.case_id, perspective=owner
        )
        if decision.candidate_count < 1 or decision.actions[-1] != EndTurn(owner):
            raise ValueError("case has no legal phase decision")
        game.end_turn()
    if not game.state.map.is_passable(spec.units[0].position):
        raise ValueError("unit starts on impassable tile")
    # Exclude disconnected mountain placements, even if all starting tiles
    # themselves are passable.
    reachable = set()
    frontier = [spec.units[0].position]
    while frontier:
        position = frontier.pop()
        if position in reachable:
            continue
        reachable.add(position)
        frontier.extend(
            neighbor
            for neighbor in game.state.map.get_neighbors(*position)
            if game.state.map.is_passable(neighbor) and neighbor not in reachable
        )
    if any(unit.position not in reachable for unit in spec.units) or any(
        city.position not in reachable for city in spec.cities
    ):
        raise ValueError("objective area is disconnected")


def generate_case(
    config: GeneratorConfig,
    *,
    family: str,
    index: int,
    stream_seed: int,
    split: str,
    excluded: set[str] | frozenset[str] = frozenset(),
) -> MatchCase:
    if (
        family not in SUPPORTED_FAMILIES
        or type(index) is not int
        or index < 0
        or type(stream_seed) is not int
        or stream_seed < 0
    ):
        raise ValueError("invalid general-combat case request")
    if split not in ("training", "validation"):
        raise ValueError("unknown general-combat split")
    case_id = f"{split}-{family}-{stream_seed}-{index:05d}"
    if config.version == TERRAIN_GENERATOR_VERSION:
        case_id += "-terrain"
    for attempt in range(config.max_attempts):
        seed = _seed(config.version, stream_seed, family, index, attempt)
        rng = random.Random(seed)
        width, height = rng.choice(config.shapes)
        try:
            spec = _make_spec(family, width, height, rng, case_id)
            profile = "open"
            if config.version == TERRAIN_GENERATOR_VERSION:
                profile = config.terrain_profiles[index % len(config.terrain_profiles)]
                spec = _terrainize(replace(spec, version=config.version), rng, profile)
            fingerprint = layout_fingerprint(spec)
            if fingerprint in excluded:
                continue
            own = [unit.position for unit in spec.units if unit.owner == Owner.ATTACKER]
            enemy = [
                unit.position for unit in spec.units if unit.owner == Owner.DEFENDER
            ]
            case = MatchCase(
                case_id,
                family,
                split,
                seed,
                fingerprint,
                min(hex_distance(a, b) for a in own for b in enemy),
                f"{len(own)}:{len(enemy)}",
                spec,
                profile,
            )
            validate_case(case)
            return case
        except ValueError:
            continue
    raise ValueError(
        f"could not generate valid {family} case after {config.max_attempts} attempts"
    )


def encode_case(case: MatchCase) -> dict:
    spec = case.spec
    payload = {
        "case_id": case.case_id,
        "family": case.family,
        "split": case.split,
        "seed": case.seed,
        "fingerprint": case.fingerprint,
        "minimum_start_distance": case.minimum_start_distance,
        "force_ratio": case.force_ratio,
        "spec": {
            "name": spec.name,
            "version": spec.version,
            "width": spec.width,
            "height": spec.height,
            "turn_limit": spec.turn_limit,
            "initiative": int(spec.initiative),
            "units": [
                {
                    "owner": int(unit.owner),
                    "kind": int(unit.kind),
                    "position": list(unit.position),
                }
                for unit in spec.units
            ],
            "cities": [
                {"owner": int(city.owner), "position": list(city.position)}
                for city in spec.cities
            ],
            "objectives": [
                {
                    "kind": objective.kind.value,
                    "target_city_id": objective.target_city_id,
                }
                for objective in spec.objectives
            ],
        },
    }
    if case.terrain_profile != "open":
        payload["terrain_profile"] = case.terrain_profile
        payload["spec"]["terrain"] = [list(row) for row in spec.terrain]
        payload["spec"]["rivers"] = [[list(a), list(b)] for a, b in spec.rivers]
    return payload


def decode_case(data: dict) -> MatchCase:
    raw = data["spec"]
    spec = MatchSpec(
        name=raw["name"],
        version=raw["version"],
        width=raw["width"],
        height=raw["height"],
        turn_limit=raw["turn_limit"],
        initiative=Owner(raw["initiative"]),
        units=tuple(
            UnitPlacement(
                Owner(unit["owner"]), UnitKind(unit["kind"]), tuple(unit["position"])
            )
            for unit in raw["units"]
        ),
        cities=tuple(
            CityPlacement(Owner(city["owner"]), tuple(city["position"]))
            for city in raw["cities"]
        ),
        objectives=tuple(
            TeamObjective(ObjectiveKind(item["kind"]), item["target_city_id"])
            for item in raw["objectives"]
        ),
        terrain=(
            None
            if "terrain" not in raw
            else tuple(tuple(row) for row in raw["terrain"])
        ),
        rivers=tuple(
            (tuple(edge[0]), tuple(edge[1])) for edge in raw.get("rivers", ())
        ),
    )
    case = MatchCase(
        data["case_id"],
        data["family"],
        data["split"],
        data["seed"],
        data["fingerprint"],
        data["minimum_start_distance"],
        data["force_ratio"],
        spec,
        data.get("terrain_profile", "open"),
    )
    validate_case(case)
    return case


def build_validation_bank(config: GeneratorConfig) -> dict:
    used: set[str] = set()
    cases = []
    for family in FAMILIES:
        for index in range(config.layouts_per_family):
            case = generate_case(
                config,
                family=family,
                index=index,
                stream_seed=config.bank_seed,
                split="validation",
                excluded=used,
            )
            used.add(case.fingerprint)
            cases.append(encode_case(case))
    payload = {
        "version": config.version,
        "generator_version": config.version,
        "bank_seed": config.bank_seed,
        "layouts_per_family": config.layouts_per_family,
        "cases": cases,
    }
    payload["digest"] = hashlib.sha256(canonical_json(payload).encode()).hexdigest()
    return payload


def build_pursuit_bank(config: GeneratorConfig) -> dict:
    """Carry over held-out terrain layouts with the new defender objective."""
    source, cases = load_validation_bank(TERRAIN_BANK, config)
    converted = []
    for case in cases:
        if case.family != "elimination_3v2":
            continue
        case_id = case.case_id.replace(case.family, PURSUIT_FAMILY)
        spec = replace(
            case.spec,
            name=case_id,
            objectives=(case.spec.objectives[0], TeamObjective(ObjectiveKind.SURVIVE)),
        )
        pursuit = replace(
            case,
            case_id=case_id,
            family=PURSUIT_FAMILY,
            spec=spec,
            fingerprint=layout_fingerprint(spec),
        )
        validate_case(pursuit)
        converted.append(encode_case(pursuit))
    payload = {
        **source,
        "version": PURSUIT_BANK_VERSION,
        "source_bank_digest": source["digest"],
        "cases": converted,
    }
    del payload["digest"]
    payload["digest"] = hashlib.sha256(canonical_json(payload).encode()).hexdigest()
    return payload


def load_validation_bank(
    path: str | Path, config: GeneratorConfig
) -> tuple[dict, tuple[MatchCase, ...]]:
    payload = json.loads(Path(path).read_text())
    digest = payload.pop("digest")
    if hashlib.sha256(canonical_json(payload).encode()).hexdigest() != digest:
        raise ValueError("general-combat bank digest differs")
    payload["digest"] = digest
    pursuit_bank = payload["version"] == PURSUIT_BANK_VERSION
    families = (PURSUIT_FAMILY,) if pursuit_bank else FAMILIES
    if (
        (pursuit_bank and config.version != TERRAIN_GENERATOR_VERSION)
        or (not pursuit_bank and payload["version"] != config.version)
        or payload["generator_version"] != config.version
        or payload["bank_seed"] != config.bank_seed
        or payload["layouts_per_family"] != config.layouts_per_family
    ):
        raise ValueError("general-combat bank version or config differs")
    cases = tuple(decode_case(data) for data in payload["cases"])
    if len(cases) != len(families) * config.layouts_per_family:
        raise ValueError("general-combat bank count differs")
    if len({case.fingerprint for case in cases}) != len(cases):
        raise ValueError("general-combat bank repeats a layout")
    if any(
        sum(case.family == family for case in cases) != config.layouts_per_family
        for family in families
    ):
        raise ValueError("general-combat bank family balance differs")
    return payload, cases


def paired_spec(case: MatchCase, initiative: Owner) -> MatchSpec:
    return replace(case.spec, initiative=initiative)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pursuit-bank", action="store_true")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace this generated bank"
    )
    args = parser.parse_args()
    if args.output is None:
        args.output = PURSUIT_BANK if args.pursuit_bank else DEFAULT_BANK
    config = GeneratorConfig.load(args.config)
    payload = (
        build_pursuit_bank(config)
        if args.pursuit_bank
        else build_validation_bank(config)
    )
    if args.output.exists() and not args.overwrite:
        existing, _ = load_validation_bank(args.output, config)
        if existing != payload:
            raise ValueError("existing validation bank differs; refusing overwrite")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"{len(payload['cases'])} cases; digest {payload['digest']}; {args.output}")


if __name__ == "__main__":
    main()
