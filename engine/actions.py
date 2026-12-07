"""Immutable action requests, event records, and rejected-action diagnostics."""

from dataclasses import dataclass
from typing import ClassVar, TypeAlias

from engine.types import ActionKind, Coordinate, EventKind, Outcome, Owner, TargetKind


@dataclass(frozen=True, slots=True)
class Move:
    unit_id: int
    destination: Coordinate
    kind: ClassVar[ActionKind] = ActionKind.MOVE


@dataclass(frozen=True, slots=True)
class MeleeAttack:
    unit_id: int
    target_kind: TargetKind
    target_id: int
    kind: ClassVar[ActionKind] = ActionKind.MELEE_ATTACK


@dataclass(frozen=True, slots=True)
class RangedAttack:
    unit_id: int
    target_kind: TargetKind
    target_id: int
    kind: ClassVar[ActionKind] = ActionKind.RANGED_ATTACK


@dataclass(frozen=True, slots=True)
class EndTurn:
    owner: Owner
    kind: ClassVar[ActionKind] = ActionKind.END_TURN


Action: TypeAlias = Move | MeleeAttack | RangedAttack | EndTurn


class IllegalAction(ValueError):
    """Rejected action with a machine-readable code; state remains unchanged."""

    def __init__(self, action: object, code: str, detail: str) -> None:
        self.action = action
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True, slots=True)
class MoveEvent:
    action_id: int
    unit_id: int
    source: Coordinate
    destination: Coordinate
    cost: int
    movement_before: int
    movement_after: int
    kind: ClassVar[EventKind] = EventKind.MOVED


@dataclass(frozen=True, slots=True)
class DamageEvent:
    action_id: int
    target_kind: TargetKind
    target_id: int
    amount: int
    hp_before: int
    hp_after: int
    kind: ClassVar[EventKind] = EventKind.DAMAGED


@dataclass(frozen=True, slots=True)
class DeathEvent:
    action_id: int
    unit_id: int
    position: Coordinate
    kind: ClassVar[EventKind] = EventKind.DIED


@dataclass(frozen=True, slots=True)
class HealEvent:
    action_id: int
    target_kind: TargetKind
    target_id: int
    amount: int
    hp_before: int
    hp_after: int
    kind: ClassVar[EventKind] = EventKind.HEALED


@dataclass(frozen=True, slots=True)
class TurnEvent:
    action_id: int
    completed_turn: int
    next_turn: int | None
    kind: ClassVar[EventKind] = EventKind.TURN_ADVANCED


@dataclass(frozen=True, slots=True)
class PhaseEvent:
    action_id: int
    owner: Owner
    turn: int
    kind: ClassVar[EventKind] = EventKind.PHASE_CHANGED


@dataclass(frozen=True, slots=True)
class CaptureEvent:
    action_id: int
    city_id: int
    unit_id: int
    position: Coordinate
    kind: ClassVar[EventKind] = EventKind.CAPTURED


@dataclass(frozen=True, slots=True)
class TerminalEvent:
    action_id: int
    outcome: Outcome
    kind: ClassVar[EventKind] = EventKind.TERMINATED


Event: TypeAlias = (
    MoveEvent
    | DamageEvent
    | DeathEvent
    | HealEvent
    | TurnEvent
    | PhaseEvent
    | CaptureEvent
    | TerminalEvent
)
