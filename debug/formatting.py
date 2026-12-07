"""Pure text formatters for tactical state, actions, and events."""

from engine.actions import (
    Action,
    CaptureEvent,
    DamageEvent,
    DeathEvent,
    EndTurn,
    Event,
    HealEvent,
    IllegalAction,
    MeleeAttack,
    Move,
    MoveEvent,
    RangedAttack,
    TerminalEvent,
    TurnEvent,
)
from engine.state import StateSnapshot
from engine.types import Coordinate, TargetKind


def coordinate_text(position: Coordinate) -> str:
    return f"({position[0]},{position[1]})"


def format_snapshot(snapshot: StateSnapshot) -> str:
    """Summarize all combat-relevant state without touching its source."""
    status = "ongoing" if snapshot.outcome is None else snapshot.outcome.value
    lines = [
        f"Turn {snapshot.turn}/{snapshot.turn_limit} | "
        f"active {snapshot.active_owner.name.lower()} | status {status}"
    ]
    for city in snapshot.cities:
        state = "active" if city.active else "captured"
        lines.append(
            f"  City {city.id} {city.owner.name.lower()} {coordinate_text(city.position)} "
            f"HP {city.hp}/{city.max_hp} {state}"
        )
    for unit in snapshot.units:
        state = "alive" if unit.alive else "dead"
        lines.append(
            f"  Unit {unit.id} {unit.owner.name.lower()} {unit.kind.name.lower()} "
            f"{coordinate_text(unit.position)} HP {unit.hp}/{unit.max_hp} "
            f"MP {unit.movement_remaining} {state} "
            f"moved={unit.moved} attacked={unit.attacked}"
        )
    return "\n".join(lines)


def format_action(action: Action) -> str:
    if isinstance(action, Move):
        return f"Move unit {action.unit_id} to {coordinate_text(action.destination)}"
    if isinstance(action, MeleeAttack):
        return f"Melee unit {action.unit_id} -> {action.target_kind.value} {action.target_id}"
    if isinstance(action, RangedAttack):
        return f"Ranged unit {action.unit_id} -> {action.target_kind.value} {action.target_id}"
    if isinstance(action, EndTurn):
        return f"EndTurn {action.owner.name.lower()}"
    return repr(action)


def _target_text(kind: TargetKind, target_id: int) -> str:
    return f"{kind.value} {target_id}"


def format_event(event: Event) -> str:
    prefix = f"[{event.action_id}] "
    if isinstance(event, MoveEvent):
        return (
            prefix + f"unit {event.unit_id} moved "
            f"{coordinate_text(event.source)} -> {coordinate_text(event.destination)} "
            f"(cost {event.cost}, MP {event.movement_before}->{event.movement_after})"
        )
    if isinstance(event, DamageEvent):
        return (
            prefix + f"{_target_text(event.target_kind, event.target_id)} took "
            f"{event.amount} damage (HP {event.hp_before}->{event.hp_after})"
        )
    if isinstance(event, DeathEvent):
        return (
            prefix + f"unit {event.unit_id} died at {coordinate_text(event.position)}"
        )
    if isinstance(event, HealEvent):
        return (
            prefix + f"{_target_text(event.target_kind, event.target_id)} healed "
            f"{event.amount} (HP {event.hp_before}->{event.hp_after})"
        )
    if isinstance(event, TurnEvent):
        next_turn = "none" if event.next_turn is None else str(event.next_turn)
        return prefix + f"turn {event.completed_turn} ended; next {next_turn}"
    if isinstance(event, CaptureEvent):
        return (
            prefix + f"unit {event.unit_id} captured city {event.city_id} "
            f"at {coordinate_text(event.position)}"
        )
    if isinstance(event, TerminalEvent):
        return prefix + f"episode ended: {event.outcome.value}"
    return prefix + repr(event)


def format_rejection(error: IllegalAction) -> str:
    return f"Rejected {format_action(error.action)}: {error.code} — {error.detail}"
