"""Objective contracts and initial states for symmetric, finite combat matches."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from engine.cities import CityStates
from engine.map import HexMap
from engine.rules import GENERAL_MATCH_RULES, Ruleset
from engine.scenarios import CityPlacement, UnitPlacement
from engine.state import GameState
from engine.types import Coordinate, Owner
from engine.units import UnitStates


class ObjectiveKind(str, Enum):
    ELIMINATE = "eliminate"
    SURVIVE = "survive"
    CAPTURE_CITY = "capture_city"
    DEFEND_CITY = "defend_city"


class MatchReason(str, Enum):
    ELIMINATION = "elimination"
    CAPTURE = "capture"
    SURVIVAL = "survival"
    DEFENSE = "defense"
    DEADLINE = "deadline"
    MUTUAL_DESTRUCTION = "mutual_destruction"
    ACTION_LIMIT = "action_limit"


@dataclass(frozen=True, slots=True)
class TeamObjective:
    kind: ObjectiveKind
    target_city_id: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ObjectiveKind):
            raise ValueError("unknown objective kind")
        if self.kind in (ObjectiveKind.CAPTURE_CITY, ObjectiveKind.DEFEND_CITY):
            if type(self.target_city_id) is not int or self.target_city_id < 0:
                raise ValueError("city objective needs a nonnegative city ID")
        elif self.target_city_id is not None:
            raise ValueError("unit objective cannot designate a city")


@dataclass(frozen=True, slots=True)
class MatchResult:
    winner: Owner | None
    reason: MatchReason
    round: int

    def __post_init__(self) -> None:
        if self.winner is not None and not isinstance(self.winner, Owner):
            raise ValueError("winner must be an Owner or None")
        if not isinstance(self.reason, MatchReason):
            raise ValueError("unknown match reason")
        if type(self.round) is not int or self.round < 1:
            raise ValueError("result round must be positive")


@dataclass(frozen=True, slots=True)
class MatchSpec:
    """One objective per side, in ATTACKER then DEFENDER order."""

    name: str
    version: int
    width: int
    height: int
    units: tuple[UnitPlacement, ...]
    cities: tuple[CityPlacement, ...]
    objectives: tuple[TeamObjective, TeamObjective]
    initiative: Owner = Owner.ATTACKER
    turn_limit: int = 30
    terrain: tuple[tuple[int, ...], ...] | None = None
    features: tuple[tuple[int, ...], ...] | None = None
    rivers: tuple[tuple[Coordinate, Coordinate], ...] = ()
    rules: Ruleset = GENERAL_MATCH_RULES

    def __post_init__(self) -> None:
        if not self.name or type(self.version) is not int or self.version < 1:
            raise ValueError("match name and version are required")
        if type(self.turn_limit) is not int or self.turn_limit < 1:
            raise ValueError("match horizon must be positive")
        if not isinstance(self.initiative, Owner):
            raise ValueError("initiative must be an Owner")
        if type(self.units) is not tuple or any(
            not isinstance(unit, UnitPlacement) for unit in self.units
        ):
            raise ValueError("match units must be placements")
        if type(self.cities) is not tuple or any(
            not isinstance(city, CityPlacement) for city in self.cities
        ):
            raise ValueError("match cities must be placements")
        if len(self.cities) > 2:
            raise ValueError("general match supports at most two cities")
        if (
            type(self.objectives) is not tuple
            or len(self.objectives) != 2
            or any(not isinstance(obj, TeamObjective) for obj in self.objectives)
        ):
            raise ValueError("one objective per team is required")
        if any(not any(unit.owner == owner for unit in self.units) for owner in Owner):
            raise ValueError("both teams need a starting unit")
        pair = tuple(obj.kind for obj in self.objectives)
        if pair not in (
            (ObjectiveKind.ELIMINATE, ObjectiveKind.ELIMINATE),
            (ObjectiveKind.ELIMINATE, ObjectiveKind.SURVIVE),
            (ObjectiveKind.SURVIVE, ObjectiveKind.ELIMINATE),
            (ObjectiveKind.CAPTURE_CITY, ObjectiveKind.DEFEND_CITY),
            (ObjectiveKind.DEFEND_CITY, ObjectiveKind.CAPTURE_CITY),
            (ObjectiveKind.CAPTURE_CITY, ObjectiveKind.CAPTURE_CITY),
        ):
            raise ValueError("unsupported objective pairing")
        if pair[0] == pair[1] == ObjectiveKind.CAPTURE_CITY:
            if len(self.cities) != 2:
                raise ValueError("city race needs two cities")
        elif ObjectiveKind.CAPTURE_CITY in pair:
            if len(self.cities) != 1:
                raise ValueError("siege needs one city")
        elif self.cities:
            raise ValueError("unit-only match cannot contain a city")
        for owner, objective in zip(Owner, self.objectives, strict=True):
            if objective.target_city_id is None:
                continue
            if objective.target_city_id >= len(self.cities):
                raise ValueError("objective city ID is absent")
            city_owner = self.cities[objective.target_city_id].owner
            if objective.kind == ObjectiveKind.CAPTURE_CITY and city_owner == owner:
                raise ValueError("capture target must be enemy-owned")
            if objective.kind == ObjectiveKind.DEFEND_CITY and city_owner != owner:
                raise ValueError("defense target must be friendly-owned")
        if len({city.position for city in self.cities}) != len(self.cities):
            raise ValueError("cities must occupy separate tiles")
        self.build_state(seed=0)

    def objective(self, owner: Owner) -> TeamObjective:
        return self.objectives[int(owner) - 1]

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
            active_owner=self.initiative,
            turn_limit=self.turn_limit,
            seed=seed,
            match_spec=self,
        )


def opponent(owner: Owner) -> Owner:
    return Owner.DEFENDER if owner == Owner.ATTACKER else Owner.ATTACKER


def resolve_match_result(
    state: GameState, *, deadline: bool = False
) -> MatchResult | None:
    """Choose a result after an atomic action or completed final round."""
    spec = state.match_spec
    if spec is None:
        raise ValueError("a general match is required")
    alive = {owner: bool(state.units.live_ids(owner)) for owner in Owner}
    captured = {
        owner: any(
            obj.kind == ObjectiveKind.CAPTURE_CITY
            and not state.cities.view(obj.target_city_id).active
            for obj in (spec.objective(owner),)
        )
        for owner in Owner
    }
    for owner in Owner:
        if captured[owner]:
            return MatchResult(owner, MatchReason.CAPTURE, state.turn)
    if not any(alive.values()):
        return MatchResult(None, MatchReason.MUTUAL_DESTRUCTION, state.turn)
    for owner in Owner:
        objective = spec.objective(owner)
        enemy = opponent(owner)
        if objective.kind == ObjectiveKind.SURVIVE:
            if not alive[owner]:
                return MatchResult(enemy, MatchReason.ELIMINATION, state.turn)
            if not alive[enemy]:
                return MatchResult(owner, MatchReason.ELIMINATION, state.turn)
        elif objective.kind == ObjectiveKind.ELIMINATE and not alive[enemy]:
            return MatchResult(owner, MatchReason.ELIMINATION, state.turn)
        elif objective.kind == ObjectiveKind.CAPTURE_CITY and not alive[owner]:
            return MatchResult(enemy, MatchReason.ELIMINATION, state.turn)
    if not deadline:
        return None
    for owner in Owner:
        kind = spec.objective(owner).kind
        if kind == ObjectiveKind.SURVIVE:
            return MatchResult(owner, MatchReason.SURVIVAL, state.turn)
        if kind == ObjectiveKind.DEFEND_CITY:
            return MatchResult(owner, MatchReason.DEFENSE, state.turn)
    return MatchResult(None, MatchReason.DEADLINE, state.turn)
