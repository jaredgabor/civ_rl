"""Validated, data-oriented scenario specifications for deterministic reset."""

from dataclasses import dataclass

from engine.cities import CityStates
from engine.map import HexMap
from engine.rules import STANDARD_RULES, Ruleset
from engine.state import GameState
from engine.types import Coordinate, Owner, UnitKind
from engine.units import UnitStates


@dataclass(frozen=True, slots=True)
class UnitPlacement:
    owner: Owner
    kind: UnitKind
    position: Coordinate


@dataclass(frozen=True, slots=True)
class CityPlacement:
    owner: Owner
    position: Coordinate


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    """Static episode setup; v1 has one passive defender city and no walls."""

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
            units.spawn(placement.owner, placement.kind, placement.position)
        for placement in self.cities:
            cities.spawn(placement.owner, placement.position)
        return GameState(
            hex_map,
            units,
            cities,
            rules=self.rules,
            turn_limit=self.turn_limit,
            seed=seed,
        )
