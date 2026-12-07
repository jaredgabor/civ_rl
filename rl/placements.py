"""Strict open-map siege placements and stable, warrior-swap-safe identities."""

import hashlib
import json
import math
from dataclasses import dataclass

from engine.geometry import hex_center
from engine.map import hex_distance
from engine.rules import STANDARD_RULES
from engine.scenarios import (
    NO_FEATURES_6X6,
    PLAIN_6X6,
    CityPlacement,
    ScenarioSpec,
    UnitPlacement,
)
from engine.types import Coordinate, Owner, UnitKind

FAMILY = "open-siege-placements-v1"
FAMILY_VERSION = 1
COORDINATES = tuple((row, col) for row in range(6) for col in range(6))
STRATA = ("2", "3", "4+")
CITY_LOCATIONS = ("interior", "edge", "corner")
BOUNDARY_EDGES = ("north", "south", "west", "east")
SPLITS = ("train", "validation", "final")


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def placement_key(
    city: Coordinate, warriors: tuple[Coordinate, Coordinate], slinger: Coordinate
) -> tuple:
    """Treat the identical warriors as unordered for identity and split checks."""
    return city, tuple(sorted(warriors)), slinger


def _coordinate(value: object) -> Coordinate:
    if (
        type(value) not in (tuple, list)
        or len(value) != 2
        or any(type(item) is not int or not 0 <= item < 6 for item in value)
    ):
        raise ValueError(f"placement coordinate must be an in-bounds pair: {value}")
    return value[0], value[1]


def validate_family(scenario: ScenarioSpec) -> None:
    """Reject any rule, roster, or board variation beyond initial positions."""
    if not isinstance(scenario, ScenarioSpec):
        raise ValueError("placement family requires a ScenarioSpec")
    if (
        scenario.version != 1
        or scenario.width != 6
        or scenario.height != 6
        or scenario.turn_limit != 20
        or scenario.terrain != PLAIN_6X6
        or scenario.features != NO_FEATURES_6X6
        or scenario.rivers != ()
        or scenario.rules != STANDARD_RULES
    ):
        raise ValueError("placement family requires the standard open 6x6 rules/map")
    expected = (
        (Owner.ATTACKER, UnitKind.WARRIOR),
        (Owner.ATTACKER, UnitKind.WARRIOR),
        (Owner.ATTACKER, UnitKind.SLINGER),
    )
    if tuple((unit.owner, unit.kind) for unit in scenario.units) != expected:
        raise ValueError("placement family requires warrior 0/1 and slinger 2")
    if len(scenario.cities) != 1 or scenario.cities[0].owner != Owner.DEFENDER:
        raise ValueError("placement family requires one passive defender city")
    positions = [unit.position for unit in scenario.units]
    positions.append(scenario.cities[0].position)
    if len(set(positions)) != 4 or any(
        position not in COORDINATES for position in positions
    ):
        raise ValueError("placement family requires four distinct in-bounds positions")
    scenario.build_state(seed=0).validate()


def _city_location(city: Coordinate) -> str:
    boundaries = sum(value in (0, 5) for value in city)
    return (
        CITY_LOCATIONS[2]
        if boundaries == 2
        else CITY_LOCATIONS[1]
        if boundaries
        else CITY_LOCATIONS[0]
    )


def _edge_starts(
    positions: tuple[Coordinate, Coordinate, Coordinate],
) -> tuple[str, ...]:
    tests = (
        ("north", lambda point: point[0] == 0),
        ("south", lambda point: point[0] == 5),
        ("west", lambda point: point[1] == 0),
        ("east", lambda point: point[1] == 5),
    )
    return tuple(name for name, predicate in tests if all(map(predicate, positions)))


def _direction_sector(
    city: Coordinate, positions: tuple[Coordinate, Coordinate, Coordinate]
) -> int:
    cx, cy = hex_center(*city)
    centers = [hex_center(*position) for position in positions]
    dx = sum(point[0] for point in centers) / 3 - cx
    dy = sum(point[1] for point in centers) / 3 - cy
    if math.hypot(dx, dy) < 1e-12:
        raise ValueError("attacker centroid coincides with city; direction undefined")
    degrees = math.degrees(math.atan2(dy, dx)) % 360
    boundary = round(degrees / 60) * 60
    if abs(degrees - boundary) < 1e-10:
        degrees = boundary % 360
    return int(degrees // 60)


@dataclass(frozen=True, slots=True)
class Placement:
    layout_id: str
    split: str
    city: Coordinate
    warriors: tuple[Coordinate, Coordinate]
    slinger: Coordinate
    minimum_distance: int
    distance_stratum: str
    direction_sector: int
    city_location: str
    edge_starts: tuple[str, ...]

    def scenario(self) -> ScenarioSpec:
        scenario = ScenarioSpec(
            name=self.layout_id,
            version=1,
            width=6,
            height=6,
            units=(
                UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, self.warriors[0]),
                UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, self.warriors[1]),
                UnitPlacement(Owner.ATTACKER, UnitKind.SLINGER, self.slinger),
            ),
            cities=(CityPlacement(Owner.DEFENDER, self.city),),
            terrain=PLAIN_6X6,
            features=NO_FEATURES_6X6,
        )
        validate_family(scenario)
        return scenario

    def to_dict(self) -> dict:
        return {
            "layout_id": self.layout_id,
            "split": self.split,
            "city": list(self.city),
            "warriors": [list(point) for point in self.warriors],
            "slinger": list(self.slinger),
            "minimum_distance": self.minimum_distance,
            "distance_stratum": self.distance_stratum,
            "direction_sector": self.direction_sector,
            "city_location": self.city_location,
            "edge_starts": list(self.edge_starts),
        }


def make_placement(
    city: Coordinate,
    warriors: tuple[Coordinate, Coordinate],
    slinger: Coordinate,
    *,
    split: str,
) -> Placement:
    if split not in SPLITS:
        raise ValueError(f"unknown placement split: {split}")
    city = _coordinate(city)
    if type(warriors) not in (tuple, list) or len(warriors) != 2:
        raise ValueError("placement requires exactly two warriors")
    normalized_warriors = tuple(sorted(_coordinate(point) for point in warriors))
    slinger = _coordinate(slinger)
    minimum_distance, stratum, sector, location, edges = placement_metadata(
        city, normalized_warriors, slinger
    )
    key = placement_key(city, normalized_warriors, slinger)
    layout_id = "p1-" + hashlib.sha256(canonical_json(key).encode()).hexdigest()[:20]
    placement = Placement(
        layout_id,
        split,
        city,
        normalized_warriors,
        slinger,
        minimum_distance,
        stratum,
        sector,
        location,
        edges,
    )
    placement.scenario()
    return placement


def placement_metadata(
    city: Coordinate, warriors: tuple[Coordinate, Coordinate], slinger: Coordinate
) -> tuple[int, str, int, str, tuple[str, ...]]:
    """Compute geometry tags without constructing an engine state."""
    positions = (*warriors, slinger)
    if len({city, *positions}) != 4:
        raise ValueError("city and attacker positions must be distinct")
    if max(hex_distance(a, b) for a in positions for b in positions) > 2:
        raise ValueError("attacker formation must have maximum pairwise distance 2")
    minimum_distance = min(hex_distance(city, position) for position in positions)
    if minimum_distance < 2:
        raise ValueError("attackers must start at least two hexes from the city")
    stratum = "2" if minimum_distance == 2 else "3" if minimum_distance == 3 else "4+"
    return (
        minimum_distance,
        stratum,
        _direction_sector(city, positions),
        _city_location(city),
        _edge_starts(positions),
    )


def placement_from_dict(value: object) -> Placement:
    if type(value) is not dict or set(value) != set(Placement.__dataclass_fields__):
        raise ValueError("placement record has missing or unknown fields")
    raw = value
    placement = make_placement(
        raw["city"], raw["warriors"], raw["slinger"], split=raw["split"]
    )
    if canonical_json(placement.to_dict()) != canonical_json(raw):
        raise ValueError("placement identity or derived tags do not match coordinates")
    return placement
