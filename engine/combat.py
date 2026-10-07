"""Pure capped damage curve and passive-city combat transition."""

import math

from engine.actions import (
    CaptureEvent,
    DamageEvent,
    DeathEvent,
    IllegalAction,
    MeleeAttack,
    RangedAttack,
    TerminalEvent,
)
from engine.legal import require_legal_action
from engine.rules import STANDARD_RULES, Ruleset
from engine.state import GameState
from engine.types import Outcome, TargetKind


def compute_damage(
    strength_att: int | float,
    strength_def: int | float,
    ranged: bool = False,
    rules: Ruleset = STANDARD_RULES,
) -> tuple[float, float]:
    """Return unrounded attack damage and simultaneous melee retaliation.

    Damage uses only fixed unit/city strengths and the ruleset curve. Health,
    terrain, rivers, support, flanking, and garrisons do not modify strength.
    """
    for strength in (strength_att, strength_def):
        if isinstance(strength, bool) or not isinstance(strength, (int, float)):
            raise ValueError("strengths must be finite numbers")
        if not math.isfinite(strength):
            raise ValueError("strengths must be finite numbers")
    if type(ranged) is not bool:
        raise ValueError("ranged must be boolean")
    delta = max(
        -rules.max_strength_delta,
        min(strength_att - strength_def, rules.max_strength_delta),
    )
    outgoing = rules.base_damage * math.exp(delta / rules.damage_curvature)
    retaliation = (
        0.0 if ranged else rules.base_damage * math.exp(-delta / rules.damage_curvature)
    )
    return outgoing, retaliation


def round_damage(raw_damage: float) -> int:
    """Convert nonnegative computed damage to integer HP loss, half-up."""
    if isinstance(raw_damage, bool) or not isinstance(raw_damage, (int, float)):
        raise ValueError("damage must be a finite nonnegative number")
    if not math.isfinite(raw_damage) or raw_damage < 0:
        raise ValueError("damage must be a finite nonnegative number")
    return math.floor(raw_damage + 0.5)


def resolve_attack(
    state: GameState, action: MeleeAttack | RangedAttack, action_id: int
) -> tuple[DamageEvent | DeathEvent | CaptureEvent | TerminalEvent, ...]:
    """Resolve one legal attack from pre-attack strengths and HP.

    Damage is computed before either side changes. A surviving melee attacker
    captures a city reduced to zero HP and enters its tile atomically. Ranged
    attacks never capture, including when the target was already at zero HP.
    """
    if not isinstance(action, (MeleeAttack, RangedAttack)):
        raise IllegalAction(action, "wrong_type", "expected an attack action")
    if type(action_id) is not int or action_id < 0:
        raise ValueError("action_id must be a nonnegative integer")
    require_legal_action(state, action)
    if action.target_kind != TargetKind.CITY:
        raise IllegalAction(action, "unsupported_target", "v1 supports city targets")

    unit = state.units.view(action.unit_id)
    city = state.cities.view(action.target_id)
    unit_type = state.rules.unit(unit.kind)
    ranged = isinstance(action, RangedAttack)
    attack_strength = unit_type.ranged_strength if ranged else unit_type.melee_strength
    raw_city, raw_unit = compute_damage(
        attack_strength, state.rules.city_strength, ranged=ranged, rules=state.rules
    )
    city_loss = state.cities.damage(city.id, round_damage(raw_city))
    unit_loss = 0 if ranged else state.units.damage(unit.id, round_damage(raw_unit))
    state.units.unit_movement_remaining[unit.id] = 0
    state.units.unit_attacked[unit.id] = True

    events: list[DamageEvent | DeathEvent | CaptureEvent | TerminalEvent] = [
        DamageEvent(
            action_id, TargetKind.CITY, city.id, city_loss, city.hp, city.hp - city_loss
        )
    ]
    if not ranged:
        events.append(
            DamageEvent(
                action_id,
                TargetKind.UNIT,
                unit.id,
                unit_loss,
                unit.hp,
                unit.hp - unit_loss,
            )
        )
        if not state.units.view(unit.id).alive:
            events.append(DeathEvent(action_id, unit.id, unit.position))

    if (
        not ranged
        and unit_type.can_capture_city
        and state.units.view(unit.id).alive
        and state.cities.view(city.id).hp == 0
    ):
        state.cities.capture(city.id)
        state.units.unit_position[unit.id] = city.position
        state.outcome = Outcome.CITY_CAPTURED
        events.append(CaptureEvent(action_id, city.id, unit.id, city.position))
        events.append(TerminalEvent(action_id, Outcome.CITY_CAPTURED))
    return tuple(events)
