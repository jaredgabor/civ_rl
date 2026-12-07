"""Versioned normalized observations for the 6x6 siege families."""

import numpy as np

from engine.map import HexMap
from engine.rules import STANDARD_RULES
from engine.scenarios import InitialSiegeScenario, ScenarioSpec
from engine.state import StateSnapshot
from engine.types import Feature, Owner, Terrain, UnitKind
from rl.config import ACTION_COUNT_FEATURE_SCALE

DYNAMIC_OBSERVATION_SIZE = 36
OBSERVATION_V2_SIZE = DYNAMIC_OBSERVATION_SIZE
TILE_COUNT = 36
HILL_OFFSET = DYNAMIC_OBSERVATION_SIZE
MOUNTAIN_OFFSET = HILL_OFFSET + TILE_COUNT
RIVER_OFFSET = MOUNTAIN_OFFSET + TILE_COUNT
UNIT_FEATURES = 10
CITY_OFFSET = 30
TURN_OFFSET = 34
ACTION_COUNT_OFFSET = 35
TYPE_ORDER = (UnitKind.WARRIOR, UnitKind.SLINGER, UnitKind.ARCHER)


def _river_edges() -> tuple[tuple[tuple[int, int], tuple[int, int]], ...]:
    board = HexMap(6, 6)
    return tuple(
        sorted(
            {
                tuple(sorted(((row, col), neighbor)))
                for row in range(6)
                for col in range(6)
                for neighbor in board.get_neighbors(row, col)
            }
        )
    )


RIVER_EDGES = _river_edges()
if len(RIVER_EDGES) != 85:  # pragma: no cover - import-time contract guard
    raise RuntimeError("the canonical 6x6 map must have exactly 85 neighbor edges")
RIVER_EDGE_INDEX = {edge: index for index, edge in enumerate(RIVER_EDGES)}
OBSERVATION_V3_SIZE = RIVER_OFFSET + len(RIVER_EDGES)
OBSERVATION_SIZE = OBSERVATION_V3_SIZE


def observation_size(version: int) -> int:
    if version == 2:
        return OBSERVATION_V2_SIZE
    if version == 3:
        return OBSERVATION_V3_SIZE
    raise ValueError("unsupported observation version")


def validate_scenario(scenario: ScenarioSpec) -> None:
    """Reject unobserved changes to the canonical scenario."""
    expected = InitialSiegeScenario()
    if (
        not isinstance(scenario, ScenarioSpec)
        or (scenario.name, scenario.version, scenario.rules)
        != (expected.name, expected.version, expected.rules)
        or scenario.build_state().snapshot() != expected.build_state().snapshot()
    ):
        raise ValueError("canonical RL mode requires initial-siege v1")


def _dynamic_values(snapshot: StateSnapshot, action_count: int) -> list[float]:
    if (
        tuple(unit.id for unit in snapshot.units) != (0, 1, 2)
        or tuple((unit.owner, unit.kind) for unit in snapshot.units)
        != (
            (Owner.ATTACKER, UnitKind.WARRIOR),
            (Owner.ATTACKER, UnitKind.WARRIOR),
            (Owner.ATTACKER, UnitKind.SLINGER),
        )
        or tuple(city.id for city in snapshot.cities) != (0,)
        or snapshot.cities[0].owner != Owner.DEFENDER
        or snapshot.turn_limit != 20
    ):
        raise ValueError("snapshot does not have the v2/v3 unit, city, and time slots")
    if type(action_count) is not int or action_count < 0:
        raise ValueError("action_count must be a nonnegative integer")
    values = []
    for unit in snapshot.units:
        values.extend(
            (
                unit.position[0] / 5,
                unit.position[1] / 5,
                unit.hp / unit.max_hp,
                unit.movement_remaining / STANDARD_RULES.unit(unit.kind).movement,
                float(unit.alive),
                float(unit.moved),
                float(unit.attacked),
                *(float(unit.kind == kind) for kind in TYPE_ORDER),
            )
        )
    city = snapshot.cities[0]
    values.extend(
        (
            city.position[0] / 5,
            city.position[1] / 5,
            city.hp / city.max_hp,
            float(city.active),
            snapshot.turn / 20,
            min(action_count / ACTION_COUNT_FEATURE_SCALE, 1.0),
        )
    )
    return values


def encode_observation(
    snapshot: StateSnapshot, action_count: int, *, version: int = 3
) -> np.ndarray:
    """Encode dynamic state plus the full static map for observation v3."""
    values = _dynamic_values(snapshot, action_count)
    if version == 2:
        if (
            any(cell != int(Terrain.PLAINS) for row in snapshot.terrain for cell in row)
            or any(
                cell != int(Feature.NONE) for row in snapshot.features for cell in row
            )
            or snapshot.rivers
        ):
            raise ValueError("observation v2 is restricted to original open maps")
    elif version == 3:
        if (
            len(snapshot.terrain) != 6
            or any(len(row) != 6 for row in snapshot.terrain)
            or any(
                cell
                not in (
                    int(Terrain.PLAINS),
                    int(Terrain.HILLS),
                    int(Terrain.MOUNTAINS),
                )
                for row in snapshot.terrain
                for cell in row
            )
            or any(
                cell != int(Feature.NONE) for row in snapshot.features for cell in row
            )
        ):
            raise ValueError(
                "observation v3 supports only 6x6 plains/hills/mountains maps"
            )
        values.extend(
            float(cell == int(Terrain.HILLS))
            for row in snapshot.terrain
            for cell in row
        )
        values.extend(
            float(cell == int(Terrain.MOUNTAINS))
            for row in snapshot.terrain
            for cell in row
        )
        rivers = {tuple(sorted(edge)) for edge in snapshot.rivers}
        if not rivers <= set(RIVER_EDGES):
            raise ValueError("snapshot contains a noncanonical river edge")
        values.extend(float(edge in rivers) for edge in RIVER_EDGES)
    else:
        raise ValueError("unsupported observation version")
    result = np.asarray(values, dtype=np.float32)
    if (
        result.shape != (observation_size(version),)
        or not np.isfinite(result).all()
        or not ((0 <= result) & (result <= 1)).all()
    ):
        raise ValueError(f"observation is outside the v{version} normalized space")
    return result
