"""Validated, data-oriented scenario specifications for deterministic reset."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from engine.cities import CityStates
from engine.map import HexMap
from engine.rules import STANDARD_RULES, Ruleset
from engine.state import GameState
from engine.types import Coordinate, Feature, Owner, Terrain, UnitKind
from engine.units import UnitStates

if TYPE_CHECKING:
    from engine.game import Game


@dataclass(frozen=True, slots=True)
class UnitPlacement:
    owner: Owner
    kind: UnitKind
    position: Coordinate
    hp: int | None = None


@dataclass(frozen=True, slots=True)
class CityPlacement:
    owner: Owner
    position: Coordinate
    hp: int | None = None


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    """Static episode setup with one defender city and optional defender units."""

    name: str
    version: int
    width: int
    height: int
    units: tuple[UnitPlacement, ...]
    cities: tuple[CityPlacement, ...]
    turn_limit: int = 20
    terrain: tuple[tuple[int, ...], ...] | None = None
    features: tuple[tuple[int, ...], ...] | None = None
    rivers: tuple[tuple[Coordinate, Coordinate], ...] = ()
    rules: Ruleset = STANDARD_RULES

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("scenario name must be nonempty")
        if type(self.version) is not int or self.version <= 0:
            raise ValueError("scenario version must be a positive integer")
        if type(self.turn_limit) is not int or self.turn_limit <= 0:
            raise ValueError("scenario turn_limit must be a positive integer")
        if type(self.units) is not tuple or any(
            not isinstance(unit, UnitPlacement) for unit in self.units
        ):
            raise ValueError("scenario units must be UnitPlacement tuples")
        if (
            type(self.cities) is not tuple
            or len(self.cities) != 1
            or any(not isinstance(city, CityPlacement) for city in self.cities)
        ):
            raise ValueError("v1 scenario requires exactly one CityPlacement")
        if self.cities[0].owner != Owner.DEFENDER:
            raise ValueError("v1 city must belong to the defender")
        if not any(unit.owner == Owner.ATTACKER for unit in self.units):
            raise ValueError("scenario needs at least one attacker")
        if self.version < 2 and any(
            placement.hp is not None for placement in (*self.units, *self.cities)
        ):
            raise ValueError("injured scenario openings require version 2 or later")
        if self.terrain is not None and (
            type(self.terrain) is not tuple
            or any(type(row) is not tuple for row in self.terrain)
        ):
            raise ValueError("scenario terrain must be nested tuples")
        if self.features is not None and (
            type(self.features) is not tuple
            or any(type(row) is not tuple for row in self.features)
        ):
            raise ValueError("scenario features must be nested tuples")
        if type(self.rivers) is not tuple:
            raise ValueError("scenario rivers must be a tuple")
        self.build_state(seed=0)

    def build_state(self, seed: int = 0) -> GameState:
        hex_map = HexMap(
            self.width,
            self.height,
            terrain=self.terrain,
            features=self.features,
            rivers=self.rivers,
        )
        units = UnitStates(max(1, len(self.units)), self.rules)
        cities = CityStates(max(1, len(self.cities)), self.rules)
        for placement in self.units:
            unit_id = units.spawn(placement.owner, placement.kind, placement.position)
            if placement.hp is not None:
                maximum = self.rules.unit(placement.kind).max_hp
                if type(placement.hp) is not int or not 1 <= placement.hp <= maximum:
                    raise ValueError("initial unit HP must be in [1, max HP]")
                units.damage(unit_id, maximum - placement.hp)
        for placement in self.cities:
            city_id = cities.spawn(placement.owner, placement.position)
            if placement.hp is not None:
                if (
                    type(placement.hp) is not int
                    or not 0 <= placement.hp <= self.rules.city_max_hp
                ):
                    raise ValueError("initial city HP must be in [0, max HP]")
                cities.damage(city_id, self.rules.city_max_hp - placement.hp)
        return GameState(
            hex_map,
            units,
            cities,
            rules=self.rules,
            turn_limit=self.turn_limit,
            seed=seed,
        )


PLAIN_6X6: tuple[tuple[int, ...], ...] = ((int(Terrain.PLAINS),) * 6,) * 6
NO_FEATURES_6X6: tuple[tuple[int, ...], ...] = ((int(Feature.NONE),) * 6,) * 6


class InitialSiegeScenario(ScenarioSpec):
    """Versioned 6×6 learning benchmark: two warriors, one slinger, one city."""

    __slots__ = ()

    def __init__(self) -> None:
        super().__init__(
            name="initial-siege",
            version=1,
            width=6,
            height=6,
            units=(
                UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (3, 1)),
                UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (4, 2)),
                UnitPlacement(Owner.ATTACKER, UnitKind.SLINGER, (2, 2)),
            ),
            cities=(CityPlacement(Owner.DEFENDER, (3, 3)),),
            turn_limit=20,
            terrain=PLAIN_6X6,
            features=NO_FEATURES_6X6,
            rivers=(),
        )


def make_initial_siege(seed: int = 0) -> "Game":
    """Create a resettable Game for the immutable benchmark layout."""
    from engine.game import Game

    return Game(InitialSiegeScenario(), seed=seed)


def melee_only_defeat_scenario() -> ScenarioSpec:
    """Named one-warrior fixture that can actually end with all attackers dead."""
    return ScenarioSpec(
        name="melee-only-defeat",
        version=1,
        width=6,
        height=6,
        units=(UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (3, 2)),),
        cities=(CityPlacement(Owner.DEFENDER, (3, 3)),),
        terrain=PLAIN_6X6,
        features=NO_FEATURES_6X6,
    )


def river_terrain_mechanics_scenario() -> ScenarioSpec:
    """Named mechanics fixture; terrain/river complexity stays out of benchmark."""
    terrain = [list(row) for row in PLAIN_6X6]
    features = [list(row) for row in NO_FEATURES_6X6]
    terrain[1][1] = int(Terrain.HILLS)
    terrain[1][2] = int(Terrain.MOUNTAINS)
    terrain[4][4] = int(Terrain.OCEAN)
    features[2][0] = int(Feature.WOODS)
    return ScenarioSpec(
        name="river-terrain-mechanics",
        version=1,
        width=6,
        height=6,
        units=(UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 1)),),
        cities=(CityPlacement(Owner.DEFENDER, (5, 5)),),
        terrain=tuple(tuple(row) for row in terrain),
        features=tuple(tuple(row) for row in features),
        rivers=(((2, 1), (2, 0)),),
    )


def archer_los_mechanics_scenario() -> ScenarioSpec:
    """Named range-two fixture with one blocked and one clear intermediate."""
    terrain = [list(row) for row in PLAIN_6X6]
    terrain[1][1] = int(Terrain.HILLS)
    return ScenarioSpec(
        name="archer-los-mechanics",
        version=1,
        width=6,
        height=6,
        units=(UnitPlacement(Owner.ATTACKER, UnitKind.ARCHER, (0, 2)),),
        cities=(CityPlacement(Owner.DEFENDER, (2, 2)),),
        terrain=tuple(tuple(row) for row in terrain),
        features=NO_FEATURES_6X6,
    )
