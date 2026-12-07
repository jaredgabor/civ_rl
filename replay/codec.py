"""Explicit JSON encoding for v1 game truth; no pickle or renderer state."""

import json
import math

from engine.actions import (
    Action,
    CaptureEvent,
    DamageEvent,
    DeathEvent,
    EndTurn,
    Event,
    HealEvent,
    MeleeAttack,
    Move,
    MoveEvent,
    PhaseEvent,
    RangedAttack,
    TerminalEvent,
    TurnEvent,
)
from engine.cities import CityView
from engine.matches import MatchReason, MatchResult
from engine.rules import Ruleset, UnitType
from engine.scenarios import CityPlacement, ScenarioSpec, UnitPlacement
from engine.state import StateSnapshot
from engine.types import Outcome, Owner, TargetKind, UnitKind
from engine.units import UnitView

RULE_FIELDS = (
    "unit_types",
    "city_max_hp",
    "city_strength",
    "unit_heal",
    "city_heal",
    "turn_limit",
    "river_surcharge",
    "min_movement_to_attack",
    "base_damage",
    "damage_curvature",
    "max_strength_delta",
)


def object_fields(value: object, fields: set[str], context: str) -> dict:
    if not isinstance(value, dict) or any(type(key) is not str for key in value):
        raise ValueError(f"{context} must be an object")
    missing, extra = fields - value.keys(), value.keys() - fields
    if missing or extra:
        raise ValueError(
            f"{context} fields: missing={sorted(missing)}, extra={sorted(extra)}"
        )
    return value


def object_optional_fields(
    value: object, required: set[str], optional: set[str], context: str
) -> dict:
    if not isinstance(value, dict) or any(type(key) is not str for key in value):
        raise ValueError(f"{context} must be an object")
    missing, extra = required - value.keys(), value.keys() - required - optional
    if missing or extra:
        raise ValueError(
            f"{context} fields: missing={sorted(missing)}, extra={sorted(extra)}"
        )
    return value


def integer(value: object, context: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{context} must be an integer >= {minimum}")
    return value


def boolean(value: object, context: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{context} must be boolean")
    return value


def string(value: object, context: str) -> str:
    if type(value) is not str:
        raise ValueError(f"{context} must be a string")
    return value


def number(value: object, context: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{context} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{context} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{context} must be a finite number")
    return result


def enum_value(enum_type, value: object, context: str):
    try:
        if enum_type in (Owner, UnitKind):
            integer(value, context, minimum=1)
        else:
            string(value, context)
        return enum_type(value)
    except ValueError as exc:
        raise ValueError(f"invalid {context}: {value!r}") from exc


def coordinate(value: object, context: str) -> tuple[int, int]:
    if type(value) is not list or len(value) != 2:
        raise ValueError(f"{context} must be a two-integer array")
    return (integer(value[0], context), integer(value[1], context))


def array(value: object, context: str) -> list:
    if type(value) is not list:
        raise ValueError(f"{context} must be an array")
    return value


def matrix(value: object, context: str) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(integer(cell, context) for cell in array(row, context))
        for row in array(value, context)
    )


def encode_rules(rules: Ruleset) -> dict:
    result = {
        "unit_types": [
            {
                "kind": int(unit.kind),
                "name": unit.name,
                "max_hp": unit.max_hp,
                "melee_strength": unit.melee_strength,
                "ranged_strength": unit.ranged_strength,
                "attack_range": unit.attack_range,
                "movement": unit.movement,
                "can_capture_city": unit.can_capture_city,
            }
            for unit in rules.unit_types
        ],
        **{key: getattr(rules, key) for key in RULE_FIELDS if key != "unit_types"},
    }
    if rules.mutual_lethal_target_survives:
        result["mutual_lethal_target_survives"] = True
    if rules.fortification_bonus:
        result["fortification_bonus"] = rules.fortification_bonus
    return result


def decode_rules(value: object) -> Ruleset:
    data = object_optional_fields(
        value,
        set(RULE_FIELDS),
        {"mutual_lethal_target_survives", "fortification_bonus"},
        "rules",
    )
    unit_fields = {
        "kind",
        "name",
        "max_hp",
        "melee_strength",
        "ranged_strength",
        "attack_range",
        "movement",
        "can_capture_city",
    }
    unit_types = []
    for index, item in enumerate(array(data["unit_types"], "rules.unit_types")):
        unit = object_fields(item, unit_fields, f"rules.unit_types[{index}]")
        unit_types.append(
            UnitType(
                enum_value(UnitKind, unit["kind"], "unit kind"),
                string(unit["name"], "unit name"),
                integer(unit["max_hp"], "max_hp", minimum=1),
                integer(unit["melee_strength"], "melee_strength", minimum=1),
                integer(unit["ranged_strength"], "ranged_strength"),
                integer(unit["attack_range"], "attack_range"),
                integer(unit["movement"], "movement", minimum=1),
                boolean(unit["can_capture_city"], "can_capture_city"),
            )
        )
    integer_fields = (
        "city_max_hp",
        "city_strength",
        "unit_heal",
        "city_heal",
        "turn_limit",
        "river_surcharge",
        "min_movement_to_attack",
    )
    numeric_fields = ("base_damage", "damage_curvature", "max_strength_delta")
    return Ruleset(
        unit_types=tuple(unit_types),
        **{key: integer(data[key], key) for key in integer_fields},
        **{key: number(data[key], key) for key in numeric_fields},
        mutual_lethal_target_survives=boolean(
            data.get("mutual_lethal_target_survives", False), "mutual lethal rule"
        ),
        fortification_bonus=integer(
            data.get("fortification_bonus", 0), "fortification bonus"
        ),
    )


def encode_scenario(scenario: ScenarioSpec) -> dict:
    snapshot = scenario.build_state().snapshot()
    return {
        "name": scenario.name,
        "version": scenario.version,
        "width": scenario.width,
        "height": scenario.height,
        "turn_limit": scenario.turn_limit,
        "terrain": [list(row) for row in snapshot.terrain],
        "features": [list(row) for row in snapshot.features],
        "rivers": [[list(a), list(b)] for a, b in snapshot.rivers],
        "units": [
            {
                "owner": int(unit.owner),
                "kind": int(unit.kind),
                "position": list(unit.position),
                **({"hp": unit.hp} if unit.hp is not None else {}),
            }
            for unit in scenario.units
        ],
        "cities": [
            {
                "owner": int(city.owner),
                "position": list(city.position),
                **({"hp": city.hp} if city.hp is not None else {}),
            }
            for city in scenario.cities
        ],
        "rules": encode_rules(scenario.rules),
    }


def decode_scenario(value: object) -> ScenarioSpec:
    data = object_fields(
        value,
        {
            "name",
            "version",
            "width",
            "height",
            "turn_limit",
            "terrain",
            "features",
            "rivers",
            "units",
            "cities",
            "rules",
        },
        "scenario",
    )
    units = []
    for index, item in enumerate(array(data["units"], "scenario.units")):
        unit = object_optional_fields(
            item, {"owner", "kind", "position"}, {"hp"}, f"unit[{index}]"
        )
        units.append(
            UnitPlacement(
                enum_value(Owner, unit["owner"], "unit owner"),
                enum_value(UnitKind, unit["kind"], "unit kind"),
                coordinate(unit["position"], "unit position"),
                integer(unit["hp"], "unit hp", minimum=1) if "hp" in unit else None,
            )
        )
    cities = []
    for index, item in enumerate(array(data["cities"], "scenario.cities")):
        city = object_optional_fields(
            item, {"owner", "position"}, {"hp"}, f"city[{index}]"
        )
        cities.append(
            CityPlacement(
                enum_value(Owner, city["owner"], "city owner"),
                coordinate(city["position"], "city position"),
                integer(city["hp"], "city hp") if "hp" in city else None,
            )
        )
    rivers = []
    for index, edge in enumerate(array(data["rivers"], "scenario.rivers")):
        if type(edge) is not list or len(edge) != 2:
            raise ValueError(f"river[{index}] must have two endpoints")
        rivers.append(
            (
                coordinate(edge[0], "river endpoint"),
                coordinate(edge[1], "river endpoint"),
            )
        )
    return ScenarioSpec(
        name=string(data["name"], "scenario.name"),
        version=integer(data["version"], "scenario.version", minimum=1),
        width=integer(data["width"], "scenario.width", minimum=1),
        height=integer(data["height"], "scenario.height", minimum=1),
        turn_limit=integer(data["turn_limit"], "scenario.turn_limit", minimum=1),
        terrain=matrix(data["terrain"], "scenario.terrain"),
        features=matrix(data["features"], "scenario.features"),
        rivers=tuple(rivers),
        units=tuple(units),
        cities=tuple(cities),
        rules=decode_rules(data["rules"]),
    )


def encode_action(action: Action) -> dict:
    if isinstance(action, Move):
        return {
            "kind": "move",
            "unit_id": action.unit_id,
            "destination": list(action.destination),
        }
    if isinstance(action, (MeleeAttack, RangedAttack)):
        return {
            "kind": action.kind.value,
            "unit_id": action.unit_id,
            "target_kind": action.target_kind.value,
            "target_id": action.target_id,
        }
    if isinstance(action, EndTurn):
        return {"kind": "end_turn", "owner": int(action.owner)}
    raise TypeError(f"unsupported action: {action!r}")


def decode_action(value: object) -> Action:
    if not isinstance(value, dict):
        raise ValueError("action must be an object")
    kind = value.get("kind")
    if kind == "move":
        data = object_fields(value, {"kind", "unit_id", "destination"}, "move action")
        return Move(
            integer(data["unit_id"], "unit_id"),
            coordinate(data["destination"], "destination"),
        )
    if kind in ("melee_attack", "ranged_attack"):
        data = object_fields(
            value, {"kind", "unit_id", "target_kind", "target_id"}, "attack action"
        )
        cls = MeleeAttack if kind == "melee_attack" else RangedAttack
        return cls(
            integer(data["unit_id"], "unit_id"),
            enum_value(TargetKind, data["target_kind"], "target_kind"),
            integer(data["target_id"], "target_id"),
        )
    if kind == "end_turn":
        data = object_fields(value, {"kind", "owner"}, "end_turn action")
        return EndTurn(enum_value(Owner, data["owner"], "owner"))
    raise ValueError(f"unknown action kind: {kind!r}")


def encode_event(event: Event) -> dict:
    data = {"kind": event.kind.value, "action_id": event.action_id}
    if isinstance(event, MoveEvent):
        data.update(
            unit_id=event.unit_id,
            source=list(event.source),
            destination=list(event.destination),
            cost=event.cost,
            movement_before=event.movement_before,
            movement_after=event.movement_after,
        )
    elif isinstance(event, (DamageEvent, HealEvent)):
        data.update(
            target_kind=event.target_kind.value,
            target_id=event.target_id,
            amount=event.amount,
            hp_before=event.hp_before,
            hp_after=event.hp_after,
        )
    elif isinstance(event, DeathEvent):
        data.update(unit_id=event.unit_id, position=list(event.position))
    elif isinstance(event, TurnEvent):
        data.update(completed_turn=event.completed_turn, next_turn=event.next_turn)
    elif isinstance(event, PhaseEvent):
        data.update(owner=int(event.owner), turn=event.turn)
    elif isinstance(event, CaptureEvent):
        data.update(
            city_id=event.city_id, unit_id=event.unit_id, position=list(event.position)
        )
    elif isinstance(event, TerminalEvent):
        data.update(outcome=event.outcome.value)
    else:
        raise TypeError(f"unsupported event: {event!r}")
    return data


def decode_event(value: object) -> Event:
    if not isinstance(value, dict):
        raise ValueError("event must be an object")
    kind = value.get("kind")
    shared = {"kind", "action_id"}
    schemas = {
        "moved": {
            "unit_id",
            "source",
            "destination",
            "cost",
            "movement_before",
            "movement_after",
        },
        "damaged": {"target_kind", "target_id", "amount", "hp_before", "hp_after"},
        "healed": {"target_kind", "target_id", "amount", "hp_before", "hp_after"},
        "died": {"unit_id", "position"},
        "turn_advanced": {"completed_turn", "next_turn"},
        "phase_changed": {"owner", "turn"},
        "captured": {"city_id", "unit_id", "position"},
        "terminated": {"outcome"},
    }
    if kind not in schemas:
        raise ValueError(f"unknown event kind: {kind!r}")
    data = object_fields(value, shared | schemas[kind], f"{kind} event")
    action_id = integer(data["action_id"], "event.action_id")
    if kind == "moved":
        return MoveEvent(
            action_id,
            integer(data["unit_id"], "unit_id"),
            coordinate(data["source"], "source"),
            coordinate(data["destination"], "destination"),
            integer(data["cost"], "cost"),
            integer(data["movement_before"], "movement_before"),
            integer(data["movement_after"], "movement_after"),
        )
    if kind in ("damaged", "healed"):
        cls = DamageEvent if kind == "damaged" else HealEvent
        return cls(
            action_id,
            enum_value(TargetKind, data["target_kind"], "target_kind"),
            integer(data["target_id"], "target_id"),
            integer(data["amount"], "amount"),
            integer(data["hp_before"], "hp_before"),
            integer(data["hp_after"], "hp_after"),
        )
    if kind == "died":
        return DeathEvent(
            action_id,
            integer(data["unit_id"], "unit_id"),
            coordinate(data["position"], "position"),
        )
    if kind == "turn_advanced":
        next_turn = data["next_turn"]
        return TurnEvent(
            action_id,
            integer(data["completed_turn"], "completed_turn", minimum=1),
            None if next_turn is None else integer(next_turn, "next_turn", minimum=1),
        )
    if kind == "phase_changed":
        return PhaseEvent(
            action_id,
            enum_value(Owner, data["owner"], "phase owner"),
            integer(data["turn"], "phase turn", minimum=1),
        )
    if kind == "captured":
        return CaptureEvent(
            action_id,
            integer(data["city_id"], "city_id"),
            integer(data["unit_id"], "unit_id"),
            coordinate(data["position"], "position"),
        )
    return TerminalEvent(action_id, enum_value(Outcome, data["outcome"], "outcome"))


def encode_snapshot(snapshot: StateSnapshot) -> dict:
    result = {
        "terrain": [list(row) for row in snapshot.terrain],
        "features": [list(row) for row in snapshot.features],
        "rivers": [[list(a), list(b)] for a, b in snapshot.rivers],
        "units": [
            {
                "id": unit.id,
                "owner": int(unit.owner),
                "kind": int(unit.kind),
                "position": list(unit.position),
                "hp": unit.hp,
                "max_hp": unit.max_hp,
                "movement_remaining": unit.movement_remaining,
                "moved": unit.moved,
                "attacked": unit.attacked,
                "alive": unit.alive,
                **({"fortified": True} if unit.fortified else {}),
            }
            for unit in snapshot.units
        ],
        "cities": [
            {
                "id": city.id,
                "owner": int(city.owner),
                "position": list(city.position),
                "hp": city.hp,
                "max_hp": city.max_hp,
                "active": city.active,
            }
            for city in snapshot.cities
        ],
        "active_owner": int(snapshot.active_owner),
        "turn": snapshot.turn,
        "turn_limit": snapshot.turn_limit,
        "rng_state": snapshot.rng_state,
        "last_event_repr": snapshot.last_event_repr,
        "outcome": None if snapshot.outcome is None else snapshot.outcome.value,
    }
    if snapshot.match_result is not None:
        result["match_result"] = {
            "winner": None
            if snapshot.match_result.winner is None
            else int(snapshot.match_result.winner),
            "reason": snapshot.match_result.reason.value,
            "round": snapshot.match_result.round,
        }
    return result


def decode_snapshot(value: object) -> StateSnapshot:
    data = object_optional_fields(
        value,
        {
            "terrain",
            "features",
            "rivers",
            "units",
            "cities",
            "active_owner",
            "turn",
            "turn_limit",
            "rng_state",
            "last_event_repr",
            "outcome",
        },
        {"match_result"},
        "final_snapshot",
    )
    units = []
    unit_fields = {
        "id",
        "owner",
        "kind",
        "position",
        "hp",
        "max_hp",
        "movement_remaining",
        "moved",
        "attacked",
        "alive",
    }
    for index, item in enumerate(array(data["units"], "snapshot.units")):
        unit = object_optional_fields(
            item, unit_fields, {"fortified"}, f"snapshot.unit[{index}]"
        )
        units.append(
            UnitView(
                integer(unit["id"], "unit.id"),
                enum_value(Owner, unit["owner"], "unit.owner"),
                enum_value(UnitKind, unit["kind"], "unit.kind"),
                coordinate(unit["position"], "unit.position"),
                integer(unit["hp"], "unit.hp"),
                integer(unit["max_hp"], "unit.max_hp"),
                integer(unit["movement_remaining"], "unit.movement_remaining"),
                boolean(unit["moved"], "unit.moved"),
                boolean(unit["attacked"], "unit.attacked"),
                boolean(unit["alive"], "unit.alive"),
                boolean(unit.get("fortified", False), "unit.fortified"),
            )
        )
    cities = []
    for index, item in enumerate(array(data["cities"], "snapshot.cities")):
        city = object_fields(
            item,
            {"id", "owner", "position", "hp", "max_hp", "active"},
            f"snapshot.city[{index}]",
        )
        cities.append(
            CityView(
                integer(city["id"], "city.id"),
                enum_value(Owner, city["owner"], "city.owner"),
                coordinate(city["position"], "city.position"),
                integer(city["hp"], "city.hp"),
                integer(city["max_hp"], "city.max_hp"),
                boolean(city["active"], "city.active"),
            )
        )
    rivers = []
    for index, edge in enumerate(array(data["rivers"], "snapshot.rivers")):
        if type(edge) is not list or len(edge) != 2:
            raise ValueError(f"snapshot.river[{index}] must have two endpoints")
        rivers.append(
            (
                coordinate(edge[0], "river endpoint"),
                coordinate(edge[1], "river endpoint"),
            )
        )
    last_event_repr = data["last_event_repr"]
    if last_event_repr is not None:
        string(last_event_repr, "last_event_repr")
    outcome = data["outcome"]
    match_result = None
    if "match_result" in data:
        result = object_fields(
            data["match_result"], {"winner", "reason", "round"}, "match_result"
        )
        winner = result["winner"]
        match_result = MatchResult(
            None if winner is None else enum_value(Owner, winner, "winner"),
            enum_value(MatchReason, result["reason"], "match reason"),
            integer(result["round"], "result round", minimum=1),
        )
    return StateSnapshot(
        terrain=matrix(data["terrain"], "snapshot.terrain"),
        features=matrix(data["features"], "snapshot.features"),
        rivers=tuple(rivers),
        units=tuple(units),
        cities=tuple(cities),
        active_owner=enum_value(Owner, data["active_owner"], "active_owner"),
        turn=integer(data["turn"], "turn", minimum=1),
        turn_limit=integer(data["turn_limit"], "turn_limit", minimum=1),
        rng_state=string(data["rng_state"], "rng_state"),
        last_event_repr=last_event_repr,
        outcome=None if outcome is None else enum_value(Outcome, outcome, "outcome"),
        match_result=match_result,
    )


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
