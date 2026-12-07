"""Generate, validate, and audit a bounded proposed Step 1 placement suite."""

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import fmean

from engine.game import Game
from engine.map import hex_distance
from engine.scenarios import InitialSiegeScenario
from engine.types import Outcome
from replay.codec import decode_action
from replay.record import record_game
from rl.placement_controller import FeasibilityError, verify_placement_win
from rl.placements import (
    BOUNDARY_EDGES,
    CITY_LOCATIONS,
    COORDINATES,
    FAMILY,
    FAMILY_VERSION,
    SPLITS,
    STRATA,
    Placement,
    canonical_json,
    make_placement,
    placement_from_dict,
    placement_key,
    placement_metadata,
)

SUITE_SCHEMA_VERSION = 1
GENERATOR_VERSION = 1
CONTROLLER_VERSION = 1
DEFAULT_SEED = 20261013
DEFAULT_SIZES = {"train": 384, "validation": 96, "final": 192}


@dataclass(frozen=True, slots=True)
class Candidate:
    city: tuple[int, int]
    warriors: tuple[tuple[int, int], tuple[int, int]]
    slinger: tuple[int, int]
    stratum: str
    direction_sector: int
    city_location: str
    edge_starts: tuple[str, ...]

    @property
    def key(self) -> tuple:
        return placement_key(self.city, self.warriors, self.slinger)

    def matches(self, kind: str, value: object) -> bool:
        if kind == "sector":
            return self.direction_sector == value
        if kind == "city_location":
            return self.city_location == value
        if kind == "edge_start":
            return value in self.edge_starts
        raise ValueError(f"unknown coverage target: {kind}")


def enumerate_candidates() -> tuple[tuple[Candidate, ...], dict]:
    """Exhaust the finite, warrior-swap-canonical compact placement space."""
    canonical = InitialSiegeScenario()
    canonical_key = placement_key(
        canonical.cities[0].position,
        (canonical.units[0].position, canonical.units[1].position),
        canonical.units[2].position,
    )
    formations = [
        (warriors, slinger)
        for slinger in COORDINATES
        for warriors in combinations(
            (point for point in COORDINATES if point != slinger), 2
        )
        if max(
            hex_distance(warriors[0], warriors[1]),
            hex_distance(warriors[0], slinger),
            hex_distance(warriors[1], slinger),
        )
        <= 2
    ]
    candidates = []
    undefined_direction = 0
    excluded_canonical = 0
    for city in COORDINATES:
        for warriors, slinger in formations:
            if city in (*warriors, slinger):
                continue
            if min(hex_distance(city, point) for point in (*warriors, slinger)) < 2:
                continue
            if placement_key(city, warriors, slinger) == canonical_key:
                excluded_canonical += 1
                continue
            try:
                _, stratum, sector, location, edges = placement_metadata(
                    city, warriors, slinger
                )
            except ValueError as error:
                if "direction undefined" not in str(error):
                    raise
                undefined_direction += 1
                continue
            candidates.append(
                Candidate(city, warriors, slinger, stratum, sector, location, edges)
            )
    keys = [item.key for item in candidates]
    if len(keys) != len(set(keys)):
        raise RuntimeError("candidate enumeration duplicated a warrior-swap key")
    counts = Counter(item.stratum for item in candidates)
    return tuple(candidates), {
        "compact_formations": len(formations),
        "eligible_placements": len(candidates),
        "excluded_canonical_and_warrior_swap": excluded_canonical,
        "undefined_centroid_direction": undefined_direction,
        "eligible_by_stratum": dict(sorted(counts.items())),
    }


def _coverage_targets() -> tuple[tuple[str, object], ...]:
    return (
        *(("edge_start", edge) for edge in BOUNDARY_EDGES),
        *(("sector", sector) for sector in range(6)),
        *(("city_location", location) for location in CITY_LOCATIONS),
    )


def _validated_sizes(sizes: dict[str, int]) -> dict[str, int]:
    if type(sizes) is not dict or set(sizes) != set(SPLITS):
        raise ValueError("suite sizes must specify train, validation, and final")
    if any(type(size) is not int or size < 54 or size % 3 for size in sizes.values()):
        raise ValueError("each split size must be divisible by 3 and at least 54")
    return {split: sizes[split] for split in SPLITS}


def suite_digest(payload: dict) -> str:
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def audit_layouts(layouts: tuple[Placement, ...]) -> dict:
    coverage = {}
    for split in SPLITS:
        rows = [layout for layout in layouts if layout.split == split]
        coverage[split] = {
            "count": len(rows),
            "distance_stratum": dict(
                sorted(Counter(layout.distance_stratum for layout in rows).items())
            ),
            "direction_sector": {
                str(sector): sum(layout.direction_sector == sector for layout in rows)
                for sector in range(6)
            },
            "city_location": {
                location: sum(layout.city_location == location for layout in rows)
                for location in CITY_LOCATIONS
            },
            "edge_start": {
                edge: sum(edge in layout.edge_starts for layout in rows)
                for edge in BOUNDARY_EDGES
            },
            "stratum_coverage": {
                stratum: {
                    "direction_sector": {
                        str(sector): sum(
                            layout.distance_stratum == stratum
                            and layout.direction_sector == sector
                            for layout in rows
                        )
                        for sector in range(6)
                    },
                    "city_location": {
                        location: sum(
                            layout.distance_stratum == stratum
                            and layout.city_location == location
                            for layout in rows
                        )
                        for location in CITY_LOCATIONS
                    },
                    "edge_start": {
                        edge: sum(
                            layout.distance_stratum == stratum
                            and edge in layout.edge_starts
                            for layout in rows
                        )
                        for edge in BOUNDARY_EDGES
                    },
                }
                for stratum in STRATA
            },
        }
    return coverage


def validate_suite(payload: object) -> tuple[Placement, ...]:
    """Recompute digest, identities, exact quotas, and split/coverage invariants."""
    fields = {
        "schema_version",
        "family",
        "family_version",
        "generator_version",
        "generator_seed",
        "sizes",
        "layouts",
        "digest",
    }
    if type(payload) is not dict or set(payload) != fields:
        raise ValueError("suite manifest has missing or unknown fields")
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
    ):
        raise ValueError("suite contract or generator seed is invalid")
    sizes = _validated_sizes(payload["sizes"])
    if type(payload["layouts"]) is not list:
        raise ValueError("suite layouts must be a list")
    expected_digest = suite_digest({key: payload[key] for key in fields - {"digest"}})
    if payload["digest"] != expected_digest:
        raise ValueError("suite content digest does not match")
    layouts = tuple(placement_from_dict(row) for row in payload["layouts"])
    if len(layouts) != sum(sizes.values()):
        raise ValueError("suite layout count differs from requested sizes")
    keys = [placement_key(row.city, row.warriors, row.slinger) for row in layouts]
    if len(keys) != len(set(keys)) or len({row.layout_id for row in layouts}) != len(
        layouts
    ):
        raise ValueError("suite repeats a layout or warrior-swapped equivalent")
    canonical = InitialSiegeScenario()
    canonical_key = placement_key(
        canonical.cities[0].position,
        (canonical.units[0].position, canonical.units[1].position),
        canonical.units[2].position,
    )
    if canonical_key in keys:
        raise ValueError("canonical benchmark must not occur in a held-out suite")
    coverage = audit_layouts(layouts)
    for split, size in sizes.items():
        if coverage[split]["count"] != size:
            raise ValueError(f"suite split {split} count differs from quota")
        if any(
            coverage[split]["distance_stratum"].get(s, 0) != size // 3 for s in STRATA
        ):
            raise ValueError(f"suite split {split} is not balanced by distance")
        for stratum in STRATA:
            tags = coverage[split]["stratum_coverage"][stratum]
            if any(not all(values.values()) for values in tags.values()):
                raise ValueError(f"suite {split}/{stratum} lacks required coverage")
    return layouts


def _reject_duplicates(pairs: list[tuple[str, object]]) -> dict:
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate suite JSON key: {key}")
        data[key] = value
    return data


def load_suite(path: str | Path) -> tuple[dict, tuple[Placement, ...]]:
    payload = json.loads(Path(path).read_text(), object_pairs_hook=_reject_duplicates)
    return payload, validate_suite(payload)


def verify_witnesses(
    suite: dict, layouts: tuple[Placement, ...], witnesses: object
) -> dict:
    """Independently replay every saved witness through the engine."""
    if (
        type(witnesses) is not dict
        or set(witnesses)
        != {"schema_version", "suite_digest", "controller_version", "witnesses"}
        or type(witnesses["schema_version"]) is not int
        or witnesses["schema_version"] != 1
        or witnesses["suite_digest"] != suite["digest"]
        or type(witnesses["controller_version"]) is not int
        or witnesses["controller_version"] != CONTROLLER_VERSION
        or type(witnesses["witnesses"]) is not list
        or len(witnesses["witnesses"]) != len(layouts)
    ):
        raise ValueError("witness file does not match the suite contract")
    for layout, entry in zip(layouts, witnesses["witnesses"]):
        if (
            type(entry) is not dict
            or set(entry)
            != {
                "layout_id",
                "split",
                "capture_turn",
                "action_count",
                "replay_digest",
                "actions",
            }
            or entry["layout_id"] != layout.layout_id
            or entry["split"] != layout.split
            or type(entry["actions"]) is not list
            or type(entry["action_count"]) is not int
            or not 1 <= entry["action_count"] <= 140
            or len(entry["actions"]) != entry["action_count"]
            or type(entry["capture_turn"]) is not int
        ):
            raise ValueError(f"witness record is invalid for {layout.layout_id}")
        game = Game(layout.scenario(), seed=0)
        for raw_action in entry["actions"]:
            game.apply(decode_action(raw_action))
        record = record_game(game)
        if (
            game.snapshot().outcome != Outcome.CITY_CAPTURED
            or game.snapshot().turn != entry["capture_turn"]
            or record.digest != entry["replay_digest"]
        ):
            raise ValueError(
                f"witness replay disagrees with engine for {layout.layout_id}"
            )
    return {
        "verified": len(layouts),
        "suite_digest": suite["digest"],
        "controller_version": CONTROLLER_VERSION,
    }


def load_and_verify_witnesses(
    path: str | Path, suite: dict, layouts: tuple[Placement, ...]
) -> dict:
    witnesses = json.loads(Path(path).read_text(), object_pairs_hook=_reject_duplicates)
    return verify_witnesses(suite, layouts, witnesses)


def generate_suite(
    *,
    seed: int = DEFAULT_SEED,
    sizes: dict[str, int] | None = None,
    excluded_keys: frozenset[tuple] = frozenset(),
) -> tuple[dict, dict, dict]:
    """Select only witnessed layouts, with exact stratified quotas and coverage."""
    if type(seed) is not int or seed < 0:
        raise ValueError("generator seed must be a nonnegative integer")
    if type(excluded_keys) is not frozenset:
        raise ValueError("excluded placement keys must be a frozenset")
    sizes = _validated_sizes(DEFAULT_SIZES if sizes is None else sizes)
    candidates, enumeration = enumerate_candidates()
    excluded_candidates = sum(row.key in excluded_keys for row in candidates)
    candidates = tuple(row for row in candidates if row.key not in excluded_keys)
    rng = random.Random(seed)
    pools = {
        stratum: [row for row in candidates if row.stratum == stratum]
        for stratum in STRATA
    }
    for pool in pools.values():
        rng.shuffle(pool)
    selected: list[Placement] = []
    witnesses = []
    used: set[tuple] = set()
    failed: dict[tuple, str] = {}
    attempts = 0

    def admit(candidate: Candidate, split: str) -> bool:
        nonlocal attempts
        if candidate.key in used or candidate.key in failed:
            return False
        placement = make_placement(
            candidate.city, candidate.warriors, candidate.slinger, split=split
        )
        attempts += 1
        try:
            game = verify_placement_win(placement.scenario())
        except FeasibilityError as error:
            failed[candidate.key] = str(error)
            return False
        record = record_game(game)  # Replays actions and compares engine truth.
        used.add(candidate.key)
        selected.append(placement)
        witnesses.append(
            {
                "layout_id": placement.layout_id,
                "split": split,
                "capture_turn": game.snapshot().turn,
                "action_count": len(record.actions),
                "replay_digest": record.digest,
                "actions": record.to_dict()["actions"],
            }
        )
        return True

    for split in SPLITS:
        for stratum in STRATA:
            pool = pools[stratum]
            quota = sizes[split] // 3
            start_count = len(selected)
            for kind, value in _coverage_targets():
                if any(
                    (kind == "sector" and item.direction_sector == value)
                    or (kind == "city_location" and item.city_location == value)
                    or (kind == "edge_start" and value in item.edge_starts)
                    for item in selected[start_count:]
                ):
                    continue
                if not any(
                    admit(candidate, split)
                    for candidate in pool
                    if candidate.matches(kind, value)
                ):
                    raise RuntimeError(
                        f"cannot cover {split}/{stratum} {kind}={value}; "
                        f"{attempts} controller attempts, {len(failed)} unverified"
                    )
            if len(selected) - start_count > quota:
                raise RuntimeError(f"coverage targets exceed {split}/{stratum} quota")
            for candidate in pool:
                if len(selected) - start_count == quota:
                    break
                admit(candidate, split)
            if len(selected) - start_count != quota:
                raise RuntimeError(
                    f"cannot fill {split}/{stratum}: {len(selected) - start_count}/{quota}; "
                    f"{attempts} controller attempts, {len(failed)} unverified"
                )

    payload = {
        "schema_version": SUITE_SCHEMA_VERSION,
        "family": FAMILY,
        "family_version": FAMILY_VERSION,
        "generator_version": GENERATOR_VERSION,
        "generator_seed": seed,
        "sizes": sizes,
        "layouts": [item.to_dict() for item in selected],
    }
    payload["digest"] = suite_digest(payload)
    validate_suite(payload)
    witness_payload = {
        "schema_version": 1,
        "suite_digest": payload["digest"],
        "controller_version": CONTROLLER_VERSION,
        "witnesses": witnesses,
    }
    turns = [item["capture_turn"] for item in witnesses]
    actions = [item["action_count"] for item in witnesses]
    audit = {
        "suite_digest": payload["digest"],
        "family": FAMILY,
        "generator_version": GENERATOR_VERSION,
        "generator_seed": seed,
        "excluded_candidates": excluded_candidates,
        "controller_version": CONTROLLER_VERSION,
        "enumeration": enumeration,
        "controller_attempts": attempts,
        "controller_verified": len(selected),
        "controller_unverified": len(failed),
        "unverified_reasons": dict(Counter(failed.values())),
        "coverage": audit_layouts(tuple(selected)),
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
    return payload, witness_payload, audit


def save_proposal(
    directory: str | Path, payload: dict, witnesses: dict, audit: dict
) -> Path:
    """Write new ignored proposal artifacts; never overwrite an existing suite."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "suite.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )
    (directory / "witnesses.json").write_text(
        json.dumps(witnesses, indent=2, allow_nan=False) + "\n"
    )
    (directory / "audit.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False) + "\n"
    )
    lines = [
        "# Proposed Step 1 placement suite: P01 audit",
        "",
        f"Suite digest: `{payload['digest']}`",
        f"Generator seed/version: {payload['generator_seed']} / {GENERATOR_VERSION}",
        f"Controller version: {CONTROLLER_VERSION}",
        f"Candidates: {audit['enumeration']['eligible_placements']}; "
        f"attempted: {audit['controller_attempts']}; "
        f"verified: {audit['controller_verified']}; "
        f"unverified: {audit['controller_unverified']}.",
        "",
        "| Split | Count | Distance 2 / 3 / 4+ | Sectors 0–5 | City interior / edge / corner | Edge starts N / S / W / E |",
        "| --- | ---: | --- | --- | --- | --- |",
    ]
    for split in SPLITS:
        row = audit["coverage"][split]
        lines.append(
            f"| {split} | {row['count']} | "
            + " / ".join(str(row["distance_stratum"][stratum]) for stratum in STRATA)
            + " | "
            + " / ".join(
                str(row["direction_sector"][str(sector)]) for sector in range(6)
            )
            + " | "
            + " / ".join(
                str(row["city_location"][location]) for location in CITY_LOCATIONS
            )
            + " | "
            + " / ".join(str(row["edge_start"][edge]) for edge in BOUNDARY_EDGES)
            + " |"
        )
    lines.extend(
        [
            "",
            "Each distance stratum within each split includes all six sectors, all three city locations, and starts on all four boundary edges.",
            "Sectors are half-open 60° bins, starting at east (positive x) and proceeding counterclockwise; exact boundaries belong to the higher-numbered bin, with 360° returning to sector 0.",
            "Edge starts mean all three attackers begin on that boundary row or column; all matching edges are recorded.",
            "Warrior swaps share one canonical identity and cannot cross splits. The original opening is excluded.",
            "Controller failures are unverified feasibility, not proof of unwinnability. Only verified layouts were admitted.",
            "Witness actions are in a separate file and must not be fed to the learner.",
            "",
            f"Witness capture turn min/mean/max: {audit['witness_capture_turn']['minimum']} / {audit['witness_capture_turn']['mean']:.2f} / {audit['witness_capture_turn']['maximum']}.",
            f"Witness action count min/mean/max: {audit['witness_action_count']['minimum']} / {audit['witness_action_count']['mean']:.2f} / {audit['witness_action_count']['maximum']}.",
        ]
    )
    (directory / "audit.md").write_text("\n".join(lines) + "\n")
    return directory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Propose verified open-siege placements"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--exclude-suite",
        type=Path,
        help="exclude every placement identity in this validated suite",
    )
    args = parser.parse_args(argv)
    excluded_keys = frozenset()
    excluded_digest = None
    if args.exclude_suite is not None:
        excluded_suite, excluded_layouts = load_suite(args.exclude_suite)
        excluded_digest = excluded_suite["digest"]
        excluded_keys = frozenset(
            placement_key(row.city, row.warriors, row.slinger)
            for row in excluded_layouts
        )
    payload, witnesses, audit = generate_suite(
        seed=args.seed, excluded_keys=excluded_keys
    )
    audit["exclusion"] = {
        "suite_path": None
        if args.exclude_suite is None
        else str(args.exclude_suite.resolve()),
        "suite_digest": excluded_digest,
        "placement_keys": len(excluded_keys),
        "excluded_candidates": audit["excluded_candidates"],
    }
    save_proposal(args.output, payload, witnesses, audit)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "suite_digest": payload["digest"],
                "layouts": len(payload["layouts"]),
                "controller_attempts": audit["controller_attempts"],
                "controller_unverified": audit["controller_unverified"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
