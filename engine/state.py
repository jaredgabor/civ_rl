"""Coherent game state, immutable inspection snapshots, and invariants."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from engine.cities import CityStates, CityView
from engine.map import HexMap
from engine.rules import STANDARD_RULES, Ruleset
from engine.types import Coordinate, Outcome, Owner
from engine.units import UnitStates, UnitView

if TYPE_CHECKING:
    from engine.matches import MatchResult, MatchSpec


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
    match_result: MatchResult | None = None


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
        match_spec: MatchSpec | None = None,
        match_result: MatchResult | None = None,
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
        self.match_spec = match_spec
        self.match_result = match_result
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

    def city_defense_strength(self, city_id: int) -> int:
        """Use a living friendly garrison's melee strength when it exceeds base."""
        city = self.cities.view(city_id)
        if not city.active:
            return self.rules.city_strength
        garrison_id = self.unit_at(city.position)
        if garrison_id is None:
            return self.rules.city_strength
        garrison = self.units.view(garrison_id)
        if garrison.owner != city.owner:
            return self.rules.city_strength
        return max(
            self.rules.city_strength,
            self.rules.unit(garrison.kind).melee_strength,
        )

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
            match_result=self.match_result,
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
            match_spec=self.match_spec,
            match_result=self.match_result,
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
        if self.match_spec is not None:
            from engine.matches import MatchResult

            if self.match_spec.rules != self.rules:
                raise ValueError("match ruleset differs from state ruleset")
            if self.match_result is not None and not isinstance(
                self.match_result, MatchResult
            ):
                raise ValueError("match result must be a MatchResult")
            expected_outcome = (
                None
                if self.match_result is None
                else Outcome.DRAW
                if self.match_result.winner is None
                else Outcome.ATTACKER_WIN
                if self.match_result.winner == Owner.ATTACKER
                else Outcome.DEFENDER_WIN
            )
            if self.outcome != expected_outcome:
                raise ValueError("match outcome and result disagree")
            if self.match_result is not None and self.match_result.round != self.turn:
                raise ValueError("match result round differs from state round")
        elif self.match_result is not None or self.outcome in (
            Outcome.ATTACKER_WIN,
            Outcome.DEFENDER_WIN,
            Outcome.DRAW,
        ):
            raise ValueError("general match result needs a match specification")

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
            if unit.fortified and (
                not unit.alive or not self.rules.fortification_bonus
            ):
                raise ValueError(f"unit {unit_id} has invalid fortification")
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
                garrison_id = self.unit_at(city.position)
                if (
                    garrison_id is not None
                    and self.units.view(garrison_id).owner != city.owner
                ):
                    raise ValueError(f"active city {city_id} overlaps a unit")

        if (
            self.match_spec is None
            and self.outcome == Outcome.CITY_CAPTURED
            and (
                self.cities.active_ids(Owner.DEFENDER)
                or not any(
                    city.owner == Owner.DEFENDER and not city.active
                    for city in self.cities.snapshot()
                )
            )
        ):
            raise ValueError("capture outcome requires a captured defender city")
        if (
            self.match_spec is None
            and self.outcome == Outcome.ATTACKERS_DESTROYED
            and self.units.live_ids(Owner.ATTACKER)
        ):
            raise ValueError("destroyed outcome requires no living attackers")
        if (
            self.match_spec is None
            and self.outcome == Outcome.TURN_LIMIT
            and self.turn != self.turn_limit
        ):
            raise ValueError("turn-limit outcome requires final turn")
        if (
            self.match_spec is None
            and self.outcome is None
            and self.cities.count
            and not self.cities.active_ids(Owner.DEFENDER)
        ):
            raise ValueError("captured defender city requires terminal outcome")
        if self.match_spec is not None:
            captured = [city for city in self.cities.snapshot() if not city.active]
            if captured and self.match_result is None:
                raise ValueError("captured match city requires terminal result")
