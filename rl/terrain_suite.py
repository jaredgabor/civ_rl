"""Generate, validate, audit, and review the Step 2 terrain suite."""

import argparse
import hashlib
import json
import random
from collections import Counter, deque
from pathlib import Path
from statistics import fmean

from engine.game import Game
from engine.map import HexMap
from engine.types import Outcome, Terrain
from replay.codec import decode_action
from replay.record import record_game
from rl.placement_suite import load_suite as load_placement_suite
from rl.placements import SPLITS, STRATA, Placement, canonical_json
from rl.terrain_controller import (
    FeasibilityError,
    verify_terrain_win,
    witness_metrics,
)
from rl.terrain_layouts import (
    COORDINATES,
    FAMILY,
    FAMILY_VERSION,
    PROFILES,
    TerrainLayout,
    make_terrain_layout,
    terrain_key,
    terrain_layout_from_dict,
)

SUITE_SCHEMA_VERSION = 1
GENERATOR_VERSION = 1
CONTROLLER_VERSION = 1
WITNESS_SCHEMA_VERSION = 1
DEFAULT_SEED = 20261014
DEFAULT_SIZES = {"train": 192, "validation": 48, "final": 96}
MAX_CANDIDATE_ATTEMPTS = 2_000


def suite_digest(payload: dict) -> str:
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def _validated_sizes(sizes: dict[str, int]) -> dict[str, int]:
    if type(sizes) is not dict or set(sizes) != set(SPLITS):
        raise ValueError("terrain suite sizes must specify all three splits")
    if any(type(size) is not int or size < 12 or size % 12 for size in sizes.values()):
        raise ValueError("each terrain split size must be a positive multiple of 12")
    return {split: sizes[split] for split in SPLITS}


def _approach_path(
    base: Placement, board: HexMap, rng: random.Random
) -> tuple[tuple[int, int], ...] | None:
    starts = [base.slinger, *base.warriors]
    start = starts[rng.randrange(len(starts))]
    parents = {start: None}
    queue = deque([start])
    goal = None
    while queue:
        point = queue.popleft()
        if board.distance(point, base.city) == 1:
            goal = point
            break
        neighbors = [
            neighbor
            for neighbor in board.get_neighbors(*point)
            if neighbor != base.city and neighbor not in parents
        ]
        rng.shuffle(neighbors)
        for neighbor in neighbors:
            parents[neighbor] = point
            queue.append(neighbor)
    if goal is None:
        return None
    path = []
    while goal is not None:
        path.append(goal)
        goal = parents[goal]
    return tuple(reversed(path))


def _connected_river(
    board: HexMap,
    seed_edge: tuple[tuple[int, int], tuple[int, int]],
    count: int,
    rng: random.Random,
) -> tuple[tuple[tuple[int, int], tuple[int, int]], ...] | None:
    edges = {tuple(sorted(seed_edge))}
    vertices = set(seed_edge)
    while len(edges) < count:
        candidates = {
            tuple(sorted((source, destination)))
            for source in vertices
            for destination in board.get_neighbors(*source)
            if board.is_passable(source)
            and board.is_passable(destination)
            and tuple(sorted((source, destination))) not in edges
        }
        if not candidates:
            return None
        edge = rng.choice(sorted(candidates))
        edges.add(edge)
        vertices.update(edge)
    return tuple(sorted(edges))


def _propose_map(
    base: Placement, profile: str, rng: random.Random
) -> tuple[tuple[tuple[int, ...], ...], tuple] | None:
    protected = {base.city, *base.warriors, base.slinger}
    terrain = [[int(Terrain.PLAINS)] * 6 for _ in range(6)]
    open_board = HexMap(6, 6)
    path = _approach_path(base, open_board, rng)
    if path is None:
        raise RuntimeError("open placement unexpectedly has no approach path")
    influence = [point for point in path[1:] if point not in protected]
    if not influence:
        return None
    available = [point for point in COORDINATES if point not in protected]

    hill_count = (
        rng.randint(4, 8)
        if profile == "hills"
        else rng.randint(2, 5)
        if profile == "mixed"
        else 0
    )
    mountain_count = (
        rng.randint(2, 5)
        if profile == "mountains"
        else rng.randint(1, 3)
        if profile == "mixed"
        else 0
    )
    river_count = (
        rng.randint(3, 6)
        if profile == "rivers"
        else rng.randint(2, 5)
        if profile == "mixed"
        else 0
    )

    hills: set[tuple[int, int]] = set()
    mountains: set[tuple[int, int]] = set()
    if hill_count:
        hills.add(rng.choice(influence))
        extras = [point for point in available if point not in hills]
        hills.update(rng.sample(extras, hill_count - len(hills)))
    if mountain_count:
        mountain_influence = []
        for _ in range(6):
            mountain_path = _approach_path(base, open_board, rng)
            mountain_influence = [
                point
                for point in mountain_path[1:]
                if point not in protected and point not in hills
            ]
            if mountain_influence:
                break
        if not mountain_influence:
            return None
        mountains.add(rng.choice(mountain_influence))
        extras = [
            point
            for point in available
            if point not in hills and point not in mountains
        ]
        mountains.update(rng.sample(extras, mountain_count - len(mountains)))
    for row, col in hills:
        terrain[row][col] = int(Terrain.HILLS)
    for row, col in mountains:
        terrain[row][col] = int(Terrain.MOUNTAINS)

    rivers = ()
    if river_count:
        board = HexMap(6, 6, terrain=terrain)
        path = _approach_path(base, board, rng)
        if path is None:
            return None
        path_edges = [
            (a, b)
            for a, b in zip(path, path[1:], strict=False)
            if board.is_passable(a) and board.is_passable(b)
        ]
        if not path_edges:
            return None
        rivers = _connected_river(board, rng.choice(path_edges), river_count, rng)
        if rivers is None:
            return None
    return tuple(tuple(row) for row in terrain), rivers


def audit_layouts(layouts: tuple[TerrainLayout, ...]) -> dict:
    result = {}
    for split in SPLITS:
        rows = [layout for layout in layouts if layout.split == split]
        result[split] = {
            "count": len(rows),
            "profile": dict(sorted(Counter(row.profile for row in rows).items())),
            "distance_stratum": dict(
                sorted(Counter(row.distance_stratum for row in rows).items())
            ),
            "profile_distance": {
                profile: {
                    stratum: sum(
                        row.profile == profile and row.distance_stratum == stratum
                        for row in rows
                    )
                    for stratum in STRATA
                }
                for profile in PROFILES
            },
            "direction_sector": {
                str(sector): sum(row.direction_sector == sector for row in rows)
                for sector in range(6)
            },
            "city_location": dict(
                sorted(Counter(row.city_location for row in rows).items())
            ),
            "edge_start": {
                edge: sum(edge in row.edge_starts for row in rows)
                for edge in ("north", "south", "west", "east")
            },
            "terrain_counts": {
                "hills": dict(sorted(Counter(row.hill_count for row in rows).items())),
                "mountains": dict(
                    sorted(Counter(row.mountain_count for row in rows).items())
                ),
                "river_edges": dict(
                    sorted(Counter(row.river_edge_count for row in rows).items())
                ),
            },
        }
    return result


def validate_suite(
    payload: object,
    placement_payload: dict,
    placements: tuple[Placement, ...],
) -> tuple[TerrainLayout, ...]:
    fields = {
        "schema_version",
        "family",
        "family_version",
        "generator_version",
        "generator_seed",
        "placement_suite_digest",
        "sizes",
        "layouts",
        "digest",
    }
    if type(payload) is not dict or set(payload) != fields:
        raise ValueError("terrain suite manifest has missing or unknown fields")
    if (
        type(payload["schema_version"]) is not int
        or payload["schema_version"] != SUITE_SCHEMA_VERSION
        or payload["family"] != FAMILY
        or type(payload["family_version"]) is not int
        or payload["family_version"] != FAMILY_VERSION
        or type(payload["generator_version"]) is not int
        or payload["generator_version"] != GENERATOR_VERSION
        or type(payload["generator_seed"]) is not int
        or payload["generator_seed"] < 0
        or payload["placement_suite_digest"] != placement_payload["digest"]
    ):
        raise ValueError("terrain suite contract or placement-suite digest is invalid")
    sizes = _validated_sizes(payload["sizes"])
    if type(payload["layouts"]) is not list:
        raise ValueError("terrain suite layouts must be a list")
    expected_digest = suite_digest({key: payload[key] for key in fields - {"digest"}})
    if payload["digest"] != expected_digest:
        raise ValueError("terrain suite content digest does not match")
    bases = {placement.layout_id: placement for placement in placements}
    if len(bases) != len(placements):
        raise ValueError("base placement IDs must be unique")
    layouts = tuple(terrain_layout_from_dict(row, bases) for row in payload["layouts"])
    if len(layouts) != sum(sizes.values()):
        raise ValueError("terrain suite layout count differs from requested sizes")
    keys = [
        terrain_key(bases[row.base_layout_id], row.terrain, row.rivers)
        for row in layouts
    ]
    if len(keys) != len(set(keys)) or len({row.layout_id for row in layouts}) != len(
        layouts
    ):
        raise ValueError("terrain suite repeats a full scenario")
    coverage = audit_layouts(layouts)
    for split, size in sizes.items():
        if coverage[split]["count"] != size:
            raise ValueError(f"terrain suite split {split} count differs from quota")
        quota = size // len(PROFILES) // len(STRATA)
        for profile in PROFILES:
            if any(
                coverage[split]["profile_distance"][profile][stratum] != quota
                for stratum in STRATA
            ):
                raise ValueError(f"terrain suite {split}/{profile} is not balanced")
    return layouts


def _reject_duplicates(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate terrain-suite JSON key: {key}")
        result[key] = value
    return result


def load_suite(
    path: str | Path, placement_suite_path: str | Path
) -> tuple[dict, tuple[TerrainLayout, ...], dict, tuple[Placement, ...]]:
    placement_payload, placements = load_placement_suite(placement_suite_path)
    payload = json.loads(Path(path).read_text(), object_pairs_hook=_reject_duplicates)
    layouts = validate_suite(payload, placement_payload, placements)
    return payload, layouts, placement_payload, placements


def verify_witnesses(
    suite: dict, layouts: tuple[TerrainLayout, ...], witnesses: object
) -> dict:
    if (
        type(witnesses) is not dict
        or set(witnesses)
        != {"schema_version", "suite_digest", "controller_version", "witnesses"}
        or witnesses["schema_version"] != WITNESS_SCHEMA_VERSION
        or witnesses["suite_digest"] != suite["digest"]
        or witnesses["controller_version"] != CONTROLLER_VERSION
        or type(witnesses["witnesses"]) is not list
        or len(witnesses["witnesses"]) != len(layouts)
    ):
        raise ValueError("terrain witness file does not match the suite contract")
    for layout, entry in zip(layouts, witnesses["witnesses"], strict=True):
        fields = {
            "layout_id",
            "split",
            "profile",
            "capture_turn",
            "action_count",
            "replay_digest",
            "hill_entries",
            "river_crossings",
            "actions",
        }
        if (
            type(entry) is not dict
            or set(entry) != fields
            or entry["layout_id"] != layout.layout_id
            or entry["split"] != layout.split
            or entry["profile"] != layout.profile
            or type(entry["actions"]) is not list
            or type(entry["action_count"]) is not int
            or not 1 <= entry["action_count"] <= 140
            or len(entry["actions"]) != entry["action_count"]
            or any(
                type(entry[name]) is not int
                for name in (
                    "capture_turn",
                    "hill_entries",
                    "river_crossings",
                )
            )
        ):
            raise ValueError(
                f"terrain witness record is invalid for {layout.layout_id}"
            )
        game = Game(layout.scenario(), seed=0)
        for raw_action in entry["actions"]:
            game.apply(decode_action(raw_action))
        record = record_game(game)
        metrics = witness_metrics(game)
        if (
            game.snapshot().outcome != Outcome.CITY_CAPTURED
            or game.snapshot().turn != entry["capture_turn"]
            or record.digest != entry["replay_digest"]
            or metrics["hill_entries"] != entry["hill_entries"]
            or metrics["river_crossings"] != entry["river_crossings"]
        ):
            raise ValueError(
                f"terrain witness replay disagrees with engine for {layout.layout_id}"
            )
    return {
        "verified": len(layouts),
        "suite_digest": suite["digest"],
        "controller_version": CONTROLLER_VERSION,
    }


def load_and_verify_witnesses(
    path: str | Path, suite: dict, layouts: tuple[TerrainLayout, ...]
) -> dict:
    witnesses = json.loads(Path(path).read_text(), object_pairs_hook=_reject_duplicates)
    return verify_witnesses(suite, layouts, witnesses)


def generate_suite(
    placement_payload: dict,
    placements: tuple[Placement, ...],
    *,
    seed: int = DEFAULT_SEED,
    sizes: dict[str, int] | None = None,
) -> tuple[dict, dict, dict]:
    if type(seed) is not int or seed < 0:
        raise ValueError("generator seed must be a nonnegative integer")
    sizes = _validated_sizes(DEFAULT_SIZES if sizes is None else sizes)
    rng = random.Random(seed)
    selected: list[TerrainLayout] = []
    witness_rows = []
    used: set[tuple] = set()
    failures: Counter[str] = Counter()
    attempts = 0
    base_use: Counter[str] = Counter()
    base_attempts: Counter[str] = Counter()
    sector_use = {split: Counter() for split in SPLITS}
    city_use = {split: Counter() for split in SPLITS}
    edge_use = {split: Counter() for split in SPLITS}

    pools = {
        (split, stratum): [
            placement
            for placement in placements
            if placement.split == split and placement.distance_stratum == stratum
        ]
        for split in SPLITS
        for stratum in STRATA
    }
    if any(not pool for pool in pools.values()):
        raise ValueError("placement suite lacks a required split/distance pool")
    for pool in pools.values():
        rng.shuffle(pool)
    pool_order = {
        (split, stratum): {
            placement.layout_id: index
            for index, placement in enumerate(pools[(split, stratum)])
        }
        for split in SPLITS
        for stratum in STRATA
    }

    for split in SPLITS:
        quota = sizes[split] // len(PROFILES) // len(STRATA)
        for profile in PROFILES:
            for stratum in STRATA:
                admitted = 0
                pool = pools[(split, stratum)]
                local_attempts = 0
                while admitted < quota and local_attempts < MAX_CANDIDATE_ATTEMPTS:
                    base = min(
                        pool,
                        key=lambda placement: (
                            base_attempts[placement.layout_id],
                            sector_use[split][placement.direction_sector],
                            city_use[split][placement.city_location],
                            sum(
                                edge_use[split][edge] for edge in placement.edge_starts
                            ),
                            base_use[placement.layout_id],
                            pool_order[(split, stratum)][placement.layout_id],
                        ),
                    )
                    base_attempts[base.layout_id] += 1
                    local_attempts += 1
                    attempts += 1
                    proposal = _propose_map(base, profile, rng)
                    if proposal is None:
                        failures["map construction failed"] += 1
                        continue
                    terrain, rivers = proposal
                    try:
                        layout = make_terrain_layout(
                            base, terrain, rivers, profile=profile
                        )
                    except ValueError as error:
                        failures[str(error)] += 1
                        continue
                    key = terrain_key(base, layout.terrain, layout.rivers)
                    if key in used:
                        failures["duplicate full scenario"] += 1
                        continue
                    try:
                        game = verify_terrain_win(layout.scenario())
                    except FeasibilityError as error:
                        failures[str(error)] += 1
                        continue
                    record = record_game(game)
                    metrics = witness_metrics(game)
                    used.add(key)
                    selected.append(layout)
                    base_use[layout.base_layout_id] += 1
                    sector_use[split][layout.direction_sector] += 1
                    city_use[split][layout.city_location] += 1
                    for edge in layout.edge_starts:
                        edge_use[split][edge] += 1
                    witness_rows.append(
                        {
                            "layout_id": layout.layout_id,
                            "split": layout.split,
                            "profile": layout.profile,
                            "capture_turn": game.snapshot().turn,
                            "action_count": len(record.actions),
                            "replay_digest": record.digest,
                            **metrics,
                            "actions": record.to_dict()["actions"],
                        }
                    )
                    admitted += 1
                if admitted != quota:
                    raise RuntimeError(
                        f"cannot fill {split}/{profile}/{stratum}: "
                        f"{admitted}/{quota} after {local_attempts} attempts"
                    )

    payload = {
        "schema_version": SUITE_SCHEMA_VERSION,
        "family": FAMILY,
        "family_version": FAMILY_VERSION,
        "generator_version": GENERATOR_VERSION,
        "generator_seed": seed,
        "placement_suite_digest": placement_payload["digest"],
        "sizes": sizes,
        "layouts": [layout.to_dict() for layout in selected],
    }
    payload["digest"] = suite_digest(payload)
    layouts = validate_suite(payload, placement_payload, placements)
    witnesses = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "suite_digest": payload["digest"],
        "controller_version": CONTROLLER_VERSION,
        "witnesses": witness_rows,
    }
    turns = [row["capture_turn"] for row in witness_rows]
    actions = [row["action_count"] for row in witness_rows]
    terrain_patterns = Counter(
        canonical_json((layout.terrain, layout.rivers)) for layout in layouts
    )
    representatives = {}
    for profile in PROFILES:
        rows = [
            row
            for row in witness_rows
            if row["profile"] == profile and row["split"] == "train"
        ]
        ordered = sorted(rows, key=lambda row: (row["action_count"], row["layout_id"]))
        representatives[profile] = {
            "short": ordered[0]["layout_id"],
            "long": ordered[-1]["layout_id"],
        }
    audit = {
        "suite_digest": payload["digest"],
        "placement_suite_digest": placement_payload["digest"],
        "family": FAMILY,
        "generator_version": GENERATOR_VERSION,
        "generator_seed": seed,
        "controller_version": CONTROLLER_VERSION,
        "candidate_attempts": attempts,
        "controller_verified": len(layouts),
        "rejected_candidates": sum(failures.values()),
        "rejection_reasons": dict(failures.most_common()),
        "coverage": audit_layouts(layouts),
        "base_placement_usage": {
            "unique": len(base_use),
            "maximum_reuse": max(base_use.values()),
        },
        "terrain_pattern_usage": {
            "unique": len(terrain_patterns),
            "repeated_patterns": sum(count > 1 for count in terrain_patterns.values()),
            "maximum_reuse": max(terrain_patterns.values()),
        },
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
        "witness_mechanic_use": {
            "hill_entries": sum(row["hill_entries"] for row in witness_rows),
            "river_crossings": sum(row["river_crossings"] for row in witness_rows),
        },
        "representatives": representatives,
    }
    verify_witnesses(payload, layouts, witnesses)
    return payload, witnesses, audit


def save_proposal(
    directory: str | Path, payload: dict, witnesses: dict, audit: dict
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for name, value in (
        ("suite.json", payload),
        ("witnesses.json", witnesses),
        ("audit.json", audit),
    ):
        (directory / name).write_text(json.dumps(value, indent=2) + "\n")
    lines = [
        "# Proposed Step 2 terrain suite: TR01 audit",
        "",
        f"Suite digest: `{payload['digest']}`",
        f"Step 1 placement digest: `{payload['placement_suite_digest']}`",
        f"Generator seed/version: {payload['generator_seed']} / {GENERATOR_VERSION}",
        f"Controller version: {CONTROLLER_VERSION}",
        f"Candidates attempted: {audit['candidate_attempts']}; "
        f"verified: {audit['controller_verified']}; "
        f"rejected: {audit['rejected_candidates']}.",
        "",
        "| Split | Count | Profiles H / M / R / mixed | Distance 2 / 3 / 4+ | Sectors 0–5 | City interior / edge / corner |",
        "| --- | ---: | --- | --- | --- | --- |",
    ]
    for split in SPLITS:
        row = audit["coverage"][split]
        lines.append(
            f"| {split} | {row['count']} | "
            + " / ".join(str(row["profile"][profile]) for profile in PROFILES)
            + " | "
            + " / ".join(str(row["distance_stratum"][stratum]) for stratum in STRATA)
            + " | "
            + " / ".join(
                str(row["direction_sector"][str(sector)]) for sector in range(6)
            )
            + " | "
            + " / ".join(
                str(row["city_location"].get(location, 0))
                for location in ("interior", "edge", "corner")
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Each split is exactly balanced across four terrain profiles and three starting-distance strata.",
            "Every named mechanic changes at least one attacker's turn-aware minimum approach cost.",
            "All admitted layouts have independently replayed engine capture witnesses.",
            "Witness actions are verification artifacts and must not be fed to the learner.",
            "Rejected candidates are generator/controller limitations, not proof of unwinnability.",
            "",
            f"Witness capture turn min/mean/max: {audit['witness_capture_turn']['minimum']} / {audit['witness_capture_turn']['mean']:.2f} / {audit['witness_capture_turn']['maximum']}.",
            f"Witness action count min/mean/max: {audit['witness_action_count']['minimum']} / {audit['witness_action_count']['mean']:.2f} / {audit['witness_action_count']['maximum']}.",
            f"Unique base placements: {audit['base_placement_usage']['unique']}; maximum reuse: {audit['base_placement_usage']['maximum_reuse']}.",
            f"Unique terrain patterns: {audit['terrain_pattern_usage']['unique']}; repeated patterns: {audit['terrain_pattern_usage']['repeated_patterns']}.",
        ]
    )
    (directory / "audit.md").write_text("\n".join(lines) + "\n")
    return directory


def save_review_artifacts(
    directory: str | Path,
    layouts: tuple[TerrainLayout, ...],
    witnesses: dict,
    audit: dict,
) -> Path:
    from render.debug_renderer import DebugRenderer

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    by_layout = {layout.layout_id: layout for layout in layouts}
    by_witness = {row["layout_id"]: row for row in witnesses["witnesses"]}
    renderer = DebugRenderer()
    for profile in PROFILES:
        for label in ("short", "long"):
            layout_id = audit["representatives"][profile][label]
            layout, witness = by_layout[layout_id], by_witness[layout_id]
            game = Game(layout.scenario(), seed=0)
            renderer.save_png(
                game.snapshot(), directory / f"{profile}-{label}-opening.png"
            )
            for raw_action in witness["actions"]:
                game.apply(decode_action(raw_action))
            record = record_game(game)
            record.save(directory / f"{profile}-{label}.json")
            last_action = game.actions[-1]
            events = tuple(
                event
                for event in game.events
                if event.action_id == len(game.actions) - 1
            )
            renderer.save_png(
                game.snapshot(),
                directory / f"{profile}-{label}-capture.png",
                last_action=last_action,
                events=events,
            )
    return directory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Propose verified terrain sieges")
    parser.add_argument("--placement-suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--split-size",
        type=int,
        help="override every split size (multiple of 12; useful for bounded banks)",
    )
    parser.add_argument("--render-review", action="store_true")
    args = parser.parse_args(argv)
    placement_payload, placements = load_placement_suite(args.placement_suite)
    payload, witnesses, audit = generate_suite(
        placement_payload,
        placements,
        seed=args.seed,
        sizes=None
        if args.split_size is None
        else {split: args.split_size for split in SPLITS},
    )
    output = save_proposal(args.output, payload, witnesses, audit)
    if args.render_review:
        layouts = validate_suite(payload, placement_payload, placements)
        save_review_artifacts(output / "review", layouts, witnesses, audit)
    print(
        json.dumps(
            {
                "output": str(output),
                "suite_digest": payload["digest"],
                "layouts": len(payload["layouts"]),
                "candidate_attempts": audit["candidate_attempts"],
                "rejected_candidates": audit["rejected_candidates"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
