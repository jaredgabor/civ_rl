"""Coherent game state, immutable inspection snapshots, and invariants."""

import json
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from engine.cities import CityStates, CityView
from engine.map import HexMap
from engine.rules import STANDARD_RULES, Ruleset
from engine.types import Coordinate, Outcome, Owner
from engine.units import UnitStates, UnitView


@dataclass(frozen=True, slots=True)
class StateSnapshot:
    terrain: tuple[tuple[int, ...], ...]
    features: tuple[tuple[int, ...], ...]
    rivers: tuple[tuple[Coordinate, Coordinate], ...]
    units: tuple[UnitView, ...]
    cities: tuple[CityView, ...]
    active_owner: Owner
    turn: int
    turn_limit: int
    rng_state: str
    last_event_repr: str | None
    outcome: Outcome | None


class GameState:
    """Owns a static map, mutable entities, turn metadata, and seeded RNG."""

    def __init__(
        self,
        hex_map: HexMap,
        units: UnitStates,
        cities: CityStates,
        *,
        rules: Ruleset = STANDARD_RULES,
        active_owner: Owner = Owner.ATTACKER,
        turn: int = 1,
        turn_limit: int | None = None,
        seed: int = 0,
        last_event: object | None = None,
        outcome: Outcome | None = None,
    ) -> None:
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.map = hex_map.copy().freeze()
        self.units = units.copy()
        self.cities = cities.copy()
        self.rules = rules
        self.active_owner = active_owner
        self.turn = turn
        self.turn_limit = rules.turn_limit if turn_limit is None else turn_limit
        self.rng = np.random.default_rng(seed)
        self.last_event = deepcopy(last_event)
        self.outcome = outcome
        self.validate()

    def unit_at(self, position: Coordinate) -> int | None:
        """Derive occupancy from live units; dead records never occupy tiles."""
        self.map._check_coord(position)
        for unit_id in self.units.live_ids():
            if self.units.view(unit_id).position == position:
                return unit_id
        return None

    def city_at(self, position: Coordinate) -> int | None:
        self.map._check_coord(position)
        for city_id in self.cities.active_ids():
            if self.cities.view(city_id).position == position:
                return city_id
        return None

    def snapshot(self) -> StateSnapshot:
        return StateSnapshot(
            terrain=tuple(
                tuple(int(value) for value in row) for row in self.map.terrain
            ),
            features=tuple(
                tuple(int(value) for value in row) for row in self.map.features
            ),
            rivers=tuple(sorted(self.map.rivers)),
            units=self.units.snapshot(),
            cities=self.cities.snapshot(),
            active_owner=self.active_owner,
            turn=self.turn,
            turn_limit=self.turn_limit,
            rng_state=json.dumps(self.rng.bit_generator.state, sort_keys=True),
            last_event_repr=None if self.last_event is None else repr(self.last_event),
            outcome=self.outcome,
        )

    def copy(self) -> "GameState":
        duplicate = GameState(
            self.map,
            self.units,
            self.cities,
            rules=self.rules,
            active_owner=self.active_owner,
            turn=self.turn,
            turn_limit=self.turn_limit,
            last_event=self.last_event,
            outcome=self.outcome,
        )
        duplicate.rng.bit_generator.state = deepcopy(self.rng.bit_generator.state)
        return duplicate

    def validate(self) -> None:
        self.map.validate()
        if self.units.rules != self.rules or self.cities.rules != self.rules:
            raise ValueError("entity rulesets must match game ruleset")
        if not isinstance(self.active_owner, Owner):
            raise ValueError("active owner must be an Owner")
        if type(self.turn) is not int or self.turn < 1:
            raise ValueError("turn must be a positive integer")
        if type(self.turn_limit) is not int or self.turn_limit < 1:
            raise ValueError("turn limit must be a positive integer")
        if self.turn > self.turn_limit:
            raise ValueError("turn exceeds turn limit")
        if self.outcome is not None and not isinstance(self.outcome, Outcome):
            raise ValueError("outcome must be an Outcome or None")

        occupied: set[Coordinate] = set()
        for unit_id in range(self.units.count):
            try:
                unit = self.units.view(unit_id)
            except ValueError as exc:
                raise ValueError(f"unit {unit_id} has invalid owner or type") from exc
            if unit.kind not in (unit_type.kind for unit_type in self.rules.unit_types):
                raise ValueError(f"unit {unit_id} has unsupported type")
            expected = self.rules.unit(unit.kind)
            if unit.max_hp != expected.max_hp or not 0 <= unit.hp <= unit.max_hp:
                raise ValueError(f"unit {unit_id} HP is invalid")
            if not 0 <= unit.movement_remaining <= expected.movement:
                raise ValueError(f"unit {unit_id} movement is invalid")
            if unit.alive != (unit.hp > 0):
                raise ValueError(f"unit {unit_id} alive flag conflicts with HP")
            if unit.alive:
                if not self.map.in_bounds(*unit.position) or not self.map.is_passable(
                    unit.position
                ):
                    raise ValueError(f"unit {unit_id} is out of bounds or impassable")
                if unit.position in occupied:
                    raise ValueError(f"duplicate unit occupancy at {unit.position}")
                occupied.add(unit.position)

        city_positions: set[Coordinate] = set()
        for city_id in range(self.cities.count):
            try:
                city = self.cities.view(city_id)
            except ValueError as exc:
                raise ValueError(f"city {city_id} has invalid owner") from exc
            if city.max_hp != self.rules.city_max_hp or not 0 <= city.hp <= city.max_hp:
                raise ValueError(f"city {city_id} HP is invalid")
            if not city.active and city.hp != 0:
                raise ValueError(f"captured city {city_id} must have zero HP")
            if not self.map.in_bounds(*city.position) or not self.map.is_passable(
                city.position
            ):
                raise ValueError(f"city {city_id} is out of bounds or impassable")
            if city.position in city_positions:
                raise ValueError(f"duplicate city position at {city.position}")
            city_positions.add(city.position)
            if city.active:
                if city.position in occupied:
                    raise ValueError(f"active city {city_id} overlaps a unit")

        if self.outcome == Outcome.CITY_CAPTURED and (
            self.cities.active_ids(Owner.DEFENDER)
            or not any(
                city.owner == Owner.DEFENDER and not city.active
                for city in self.cities.snapshot()
            )
        ):
            raise ValueError("capture outcome requires a captured defender city")
        if self.outcome == Outcome.ATTACKERS_DESTROYED and self.units.live_ids(
            Owner.ATTACKER
        ):
            raise ValueError("destroyed outcome requires no living attackers")
        if self.outcome == Outcome.TURN_LIMIT and self.turn != self.turn_limit:
            raise ValueError("turn-limit outcome requires final turn")
        if (
            self.outcome is None
            and self.cities.count
            and not self.cities.active_ids(Owner.DEFENDER)
        ):
            raise ValueError("captured defender city requires terminal outcome")
