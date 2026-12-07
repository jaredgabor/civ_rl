"""Seeded open-map scenario generation for a single defended city."""

from collections import deque

import numpy as np

from engine.map import HexMap
from engine.scenarios import CityPlacement, ScenarioSpec, UnitPlacement
from engine.types import Coordinate, Owner, UnitKind

DEFENDED_SCENARIO_VERSION = 1
MAX_PLACEMENT_ATTEMPTS = 512


def _route_exists(
    hex_map: HexMap,
    start: Coordinate,
    goals: set[Coordinate],
    blocked: set[Coordinate],
) -> bool:
    """Check static reachability with occupied tiles excluded."""
    if start in blocked or not hex_map.is_passable(start):
        return False
    visited = {start}
    queue = deque([start])
    while queue:
        position = queue.popleft()
        if position in goals:
            return True
        for neighbor in hex_map.get_neighbors(*position):
            if (
                neighbor not in visited
                and neighbor not in blocked
                and hex_map.is_passable(neighbor)
            ):
                visited.add(neighbor)
                queue.append(neighbor)
    return False


def _placement_reachable(
    hex_map: HexMap,
    city: Coordinate,
    defender: Coordinate,
    attackers: tuple[Coordinate, ...],
) -> bool:
    """Require a garrison route and at least one city-approach route.

    This is a static movement check, not a promise of victory against a
    particular defender policy. Other attackers temporarily block each route;
    the defender's tile and the active city block attacker movement.
    """
    attacker_tiles = set(attackers)
    if not _route_exists(hex_map, defender, {city}, attacker_tiles):
        return False
    city_neighbors = set(hex_map.get_neighbors(*city))
    for attacker in attackers:
        blocked = (attacker_tiles - {attacker}) | {defender, city}
        if _route_exists(hex_map, attacker, city_neighbors, blocked):
            return True
    return False


def make_defended_city_scenario(
    seed: int,
    *,
    attacker_count: int = 3,
    width: int = 6,
    height: int = 6,
    defender_kind: UnitKind = UnitKind.WARRIOR,
    allow_archer: bool = False,
) -> ScenarioSpec:
    """Create an open map with a defender exactly two hexes from its city.

    Positions are sampled from a fixed seed, resampling layouts without a
    static defender-to-city route and an attacker-to-city-approach route.
    The defender is a warrior until the caller explicitly opens the archer
    gate. The reachability check does not guarantee tactical victory.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(attacker_count) is not int or not 3 <= attacker_count <= 6:
        raise ValueError("attacker_count must be between 3 and 6")
    for name, value in (("width", width), ("height", height)):
        if type(value) is not int or value < 4:
            raise ValueError(f"{name} must be an integer of at least 4")
    if not isinstance(defender_kind, UnitKind) or defender_kind not in (
        UnitKind.WARRIOR,
        UnitKind.ARCHER,
    ):
        raise ValueError("defender_kind must be WARRIOR or ARCHER")
    if type(allow_archer) is not bool:
        raise ValueError("allow_archer must be boolean")
    if defender_kind == UnitKind.ARCHER and not allow_archer:
        raise ValueError("archer scenarios require the warrior-stage gate")

    rng = np.random.default_rng(seed)
    hex_map = HexMap(width, height)
    positions = [(row, col) for row in range(height) for col in range(width)]
    for _ in range(MAX_PLACEMENT_ATTEMPTS):
        rng.shuffle(positions)
        city_position = positions[0]
        defender_position = next(
            (
                position
                for position in positions[1:]
                if hex_map.distance(city_position, position) == 2
            ),
            None,
        )
        if defender_position is None:
            continue
        attacker_positions = tuple(
            position
            for position in positions
            if position not in (city_position, defender_position)
        )[:attacker_count]
        if len(attacker_positions) != attacker_count or not _placement_reachable(
            hex_map, city_position, defender_position, attacker_positions
        ):
            continue
        units = tuple(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, position)
            for position in attacker_positions
        ) + (UnitPlacement(Owner.DEFENDER, defender_kind, defender_position),)
        return ScenarioSpec(
            name=(
                f"defended-city-v{DEFENDED_SCENARIO_VERSION}-"
                f"{width}x{height}-a{attacker_count}-"
                f"{defender_kind.name.lower()}-s{seed}"
            ),
            version=DEFENDED_SCENARIO_VERSION,
            width=width,
            height=height,
            units=units,
            cities=(CityPlacement(Owner.DEFENDER, city_position),),
        )
    raise ValueError("could not place a reachable defended city")
