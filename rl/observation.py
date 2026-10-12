"""35 normalized features for the fixed initial-siege v1 contract."""

import numpy as np

from engine.rules import STANDARD_RULES
from engine.scenarios import InitialSiegeScenario, ScenarioSpec
from engine.state import StateSnapshot
from engine.types import UnitKind

OBSERVATION_SIZE = 35
UNIT_FEATURES = 10
CITY_OFFSET = 30
TURN_OFFSET = 34
TYPE_ORDER = (UnitKind.WARRIOR, UnitKind.SLINGER, UnitKind.ARCHER)


def validate_scenario(scenario: ScenarioSpec) -> None:
    """Reject unobserved changes to the fixed map, rules, roster, or deadline."""
    expected = InitialSiegeScenario()
    if (
        not isinstance(scenario, ScenarioSpec)
        or (scenario.name, scenario.version, scenario.rules)
        != (expected.name, expected.version, expected.rules)
        or scenario.build_state().snapshot() != expected.build_state().snapshot()
    ):
        raise ValueError(
            "RL observation v1 supports only the canonical initial-siege v1 scenario"
        )


def encode_observation(snapshot: StateSnapshot) -> np.ndarray:
    """Return a fresh array; flags distinguish zero HP from city capture."""
    if (
        tuple(unit.id for unit in snapshot.units) != (0, 1, 2)
        or tuple(city.id for city in snapshot.cities) != (0,)
        or snapshot.turn_limit != 20
    ):
        raise ValueError("snapshot does not have the v1 unit/city/time slots")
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
        )
    )
    result = np.asarray(values, dtype=np.float32)
    if (
        result.shape != (OBSERVATION_SIZE,)
        or not np.isfinite(result).all()
        or not ((0 <= result) & (result <= 1)).all()
    ):
        raise ValueError("observation is outside the v1 normalized space")
    return result
