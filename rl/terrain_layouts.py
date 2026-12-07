"""Strict Step 2 terrain layouts built over accepted Step 1 placements."""

import hashlib
from collections import deque
from dataclasses import dataclass

from engine.map import HexMap
from engine.rules import STANDARD_RULES
from engine.scenarios import NO_FEATURES_6X6, CityPlacement, ScenarioSpec, UnitPlacement
from engine.types import Coordinate, Owner, Terrain, UnitKind
from rl.placements import SPLITS, Placement, canonical_json, placement_key
from rl.terrain_pathing import approach_costs

FAMILY = "terrain-siege-v1"
FAMILY_VERSION = 1
PROFILES = ("hills", "mountains", "rivers", "mixed")
MECHANISMS = ("hills", "mountains", "rivers")
COORDINATES = tuple((row, col) for row in range(6) for col in range(6))


def _terrain_matrix(value: object) -> tuple[tuple[int, ...], ...]:
    if (
        type(value) not in (tuple, list)
        or len(value) != 6
        or any(type(row) not in (tuple, list) or len(row) != 6 for row in value)
    ):
        raise ValueError("terrain must be a 6x6 matrix")
    result = []
    for row in value:
        converted = []
        for cell in row:
            if type(cell) is not int:
                raise ValueError("terrain cells must be integer terrain IDs")
            try:
                terrain = Terrain(cell)
            except ValueError as exc:
                raise ValueError(f"invalid terrain value: {cell}") from exc
            if terrain not in (Terrain.PLAINS, Terrain.HILLS, Terrain.MOUNTAINS):
                raise ValueError("terrain family permits only plains, hills, mountains")
            converted.append(int(terrain))
        result.append(tuple(converted))
    return tuple(result)


def _coordinate(value: object) -> Coordinate:
    if (
        type(value) not in (tuple, list)
        or len(value) != 2
        or any(type(item) is not int or not 0 <= item < 6 for item in value)
    ):
        raise ValueError(f"invalid terrain coordinate: {value}")
    return value[0], value[1]


def canonical_rivers(value: object) -> tuple[tuple[Coordinate, Coordinate], ...]:
    if type(value) not in (tuple, list):
        raise ValueError("rivers must be a sequence")
    edges = []
    board = HexMap(6, 6)
    for edge in value:
        if type(edge) not in (tuple, list) or len(edge) != 2:
            raise ValueError("river edge must contain two endpoints")
        a, b = _coordinate(edge[0]), _coordinate(edge[1])
        if not board.are_neighbors(a, b):
            raise ValueError("river endpoints must be adjacent")
        edges.append(tuple(sorted((a, b))))
    if len(edges) != len(set(edges)):
        raise ValueError("river edges must be unique")
    return tuple(sorted(edges))


def _river_connected(rivers: tuple[tuple[Coordinate, Coordinate], ...]) -> bool:
    if not rivers:
        return True
    adjacency: dict[Coordinate, set[Coordinate]] = {}
    for a, b in rivers:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    seen = {rivers[0][0]}
    queue = deque(seen)
    while queue:
        for point in adjacency[queue.popleft()]:
            if point not in seen:
                seen.add(point)
                queue.append(point)
    return seen == set(adjacency)


def validate_family(scenario: ScenarioSpec) -> None:
    """Reject rules, roster, features, or map types outside terrain-siege-v1."""
    if not isinstance(scenario, ScenarioSpec):
        raise ValueError("terrain family requires a ScenarioSpec")
    if (
        scenario.version != 1
        or scenario.width != 6
        or scenario.height != 6
        or scenario.turn_limit != 20
        or scenario.rules != STANDARD_RULES
        or scenario.features != NO_FEATURES_6X6
    ):
        raise ValueError(
            "terrain family requires the standard rules, roster, and 6x6 map"
        )
    terrain = _terrain_matrix(scenario.terrain)
    rivers = canonical_rivers(scenario.rivers)
    expected = (
        (Owner.ATTACKER, UnitKind.WARRIOR),
        (Owner.ATTACKER, UnitKind.WARRIOR),
        (Owner.ATTACKER, UnitKind.SLINGER),
    )
    if tuple((unit.owner, unit.kind) for unit in scenario.units) != expected:
        raise ValueError("terrain family requires warrior 0/1 and slinger 2")
    if len(scenario.cities) != 1 or scenario.cities[0].owner != Owner.DEFENDER:
        raise ValueError("terrain family requires one passive defender city")
    positions = tuple(unit.position for unit in scenario.units)
    city = scenario.cities[0].position
    if len({city, *positions}) != 4:
        raise ValueError("terrain family positions must be distinct")
    if any(terrain[row][col] != int(Terrain.PLAINS) for row, col in (city, *positions)):
        raise ValueError("units and city must start on plains")
    board = HexMap(6, 6, terrain=terrain, features=NO_FEATURES_6X6, rivers=rivers)
    if any(not board.is_passable(a) or not board.is_passable(b) for a, b in rivers):
        raise ValueError("rivers must join passable land tiles")
    if (
        len([point for point in board.get_neighbors(*city) if board.is_passable(point)])
        < 2
    ):
        raise ValueError("city must retain at least two passable attack tiles")
    costs = approach_costs(board, positions, city, scenario.rules)
    if any(cost is None for cost in costs):
        raise ValueError("every attacker must have a passable route to the city")
    scenario.build_state(seed=0).validate()


def _counterfactual_board(scenario: ScenarioSpec, mechanism: str) -> HexMap:
    terrain = [list(row) for row in scenario.terrain]
    if mechanism == "hills":
        replace_type = Terrain.HILLS
    elif mechanism == "mountains":
        replace_type = Terrain.MOUNTAINS
    elif mechanism == "rivers":
        return HexMap(6, 6, terrain=terrain, features=NO_FEATURES_6X6)
    else:
        raise ValueError(f"unknown terrain mechanism: {mechanism}")
    for row, col in COORDINATES:
        if terrain[row][col] == int(replace_type):
            terrain[row][col] = int(Terrain.PLAINS)
    return HexMap(
        6,
        6,
        terrain=tuple(tuple(row) for row in terrain),
        features=NO_FEATURES_6X6,
        rivers=scenario.rivers,
    )


def affected_mechanisms(scenario: ScenarioSpec) -> tuple[str, ...]:
    validate_family(scenario)
    board = scenario.build_state(seed=0).map
    positions = tuple(unit.position for unit in scenario.units)
    city = scenario.cities[0].position
    actual = approach_costs(board, positions, city, scenario.rules)
    affected = []
    for mechanism in MECHANISMS:
        present = (
            any(int(Terrain.HILLS) in row for row in scenario.terrain)
            if mechanism == "hills"
            else any(int(Terrain.MOUNTAINS) in row for row in scenario.terrain)
            if mechanism == "mountains"
            else bool(scenario.rivers)
        )
        if not present:
            continue
        counter = approach_costs(
            _counterfactual_board(scenario, mechanism),
            positions,
            city,
            scenario.rules,
        )
        if any(
            before is not None and after is not None and before > after
            for before, after in zip(actual, counter, strict=True)
        ):
            affected.append(mechanism)
    return tuple(affected)


def terrain_key(
    base: Placement,
    terrain: tuple[tuple[int, ...], ...],
    rivers: tuple[tuple[Coordinate, Coordinate], ...],
) -> tuple:
    return placement_key(base.city, base.warriors, base.slinger), terrain, rivers


@dataclass(frozen=True, slots=True)
class TerrainLayout:
    layout_id: str
    split: str
    base_layout_id: str
    city: Coordinate
    warriors: tuple[Coordinate, Coordinate]
    slinger: Coordinate
    distance_stratum: str
    direction_sector: int
    city_location: str
    edge_starts: tuple[str, ...]
    profile: str
    terrain: tuple[tuple[int, ...], ...]
    rivers: tuple[tuple[Coordinate, Coordinate], ...]
    hill_count: int
    mountain_count: int
    river_edge_count: int
    affected_mechanisms: tuple[str, ...]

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
            terrain=self.terrain,
            features=NO_FEATURES_6X6,
            rivers=self.rivers,
        )
        validate_family(scenario)
        return scenario

    def to_dict(self) -> dict:
        return {
            "layout_id": self.layout_id,
            "split": self.split,
            "base_layout_id": self.base_layout_id,
            "city": list(self.city),
            "warriors": [list(point) for point in self.warriors],
            "slinger": list(self.slinger),
            "distance_stratum": self.distance_stratum,
            "direction_sector": self.direction_sector,
            "city_location": self.city_location,
            "edge_starts": list(self.edge_starts),
            "profile": self.profile,
            "terrain": [list(row) for row in self.terrain],
            "rivers": [[list(a), list(b)] for a, b in self.rivers],
            "hill_count": self.hill_count,
            "mountain_count": self.mountain_count,
            "river_edge_count": self.river_edge_count,
            "affected_mechanisms": list(self.affected_mechanisms),
        }


def make_terrain_layout(
    base: Placement,
    terrain: object,
    rivers: object,
    *,
    profile: str,
) -> TerrainLayout:
    if not isinstance(base, Placement) or base.split not in SPLITS:
        raise ValueError("terrain layout requires a valid Step 1 base placement")
    if profile not in PROFILES:
        raise ValueError(f"unknown terrain profile: {profile}")
    matrix = _terrain_matrix(terrain)
    river_edges = canonical_rivers(rivers)
    scenario = ScenarioSpec(
        name="terrain-candidate",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, base.warriors[0]),
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, base.warriors[1]),
            UnitPlacement(Owner.ATTACKER, UnitKind.SLINGER, base.slinger),
        ),
        cities=(CityPlacement(Owner.DEFENDER, base.city),),
        terrain=matrix,
        features=NO_FEATURES_6X6,
        rivers=river_edges,
    )
    validate_family(scenario)
    hills = sum(cell == int(Terrain.HILLS) for row in matrix for cell in row)
    mountains = sum(cell == int(Terrain.MOUNTAINS) for row in matrix for cell in row)
    expected = {
        "hills": ((4, 8), (0, 0), (0, 0), ("hills",)),
        "mountains": ((0, 0), (2, 5), (0, 0), ("mountains",)),
        "rivers": ((0, 0), (0, 0), (3, 6), ("rivers",)),
        "mixed": ((2, 5), (1, 3), (2, 5), MECHANISMS),
    }[profile]
    counts = (hills, mountains, len(river_edges))
    if any(
        not low <= count <= high
        for count, (low, high) in zip(counts, expected[:3], strict=True)
    ):
        raise ValueError(f"terrain counts do not match {profile} profile")
    if river_edges and not _river_connected(river_edges):
        raise ValueError("profile rivers must form one connected feature")
    affected = affected_mechanisms(scenario)
    if any(mechanism not in affected for mechanism in expected[3]):
        raise ValueError(f"{profile} terrain is decorative rather than route-affecting")
    key = terrain_key(base, matrix, river_edges)
    layout_id = "t2-" + hashlib.sha256(canonical_json(key).encode()).hexdigest()[:20]
    return TerrainLayout(
        layout_id,
        base.split,
        base.layout_id,
        base.city,
        base.warriors,
        base.slinger,
        base.distance_stratum,
        base.direction_sector,
        base.city_location,
        base.edge_starts,
        profile,
        matrix,
        river_edges,
        hills,
        mountains,
        len(river_edges),
        affected,
    )


def terrain_layout_from_dict(
    value: object, bases: dict[str, Placement]
) -> TerrainLayout:
    if type(value) is not dict or set(value) != set(TerrainLayout.__dataclass_fields__):
        raise ValueError("terrain layout record has missing or unknown fields")
    base_id = value["base_layout_id"]
    if type(base_id) is not str or base_id not in bases:
        raise ValueError("terrain layout references an unknown base placement")
    base = bases[base_id]
    layout = make_terrain_layout(
        base, value["terrain"], value["rivers"], profile=value["profile"]
    )
    if canonical_json(layout.to_dict()) != canonical_json(value):
        raise ValueError("terrain layout identity or derived fields do not match")
    return layout
