"""Pure capped damage curve and city/unit combat transitions."""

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
    """Return unrounded attack damage and simultaneous melee retaliation."""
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
    """Resolve one legal city or unit attack from pre-attack strengths and HP."""
    if not isinstance(action, (MeleeAttack, RangedAttack)):
        raise IllegalAction(action, "wrong_type", "expected an attack action")
    if type(action_id) is not int or action_id < 0:
        raise ValueError("action_id must be a nonnegative integer")
    require_legal_action(state, action)
    unit = state.units.view(action.unit_id)
    unit_type = state.rules.unit(unit.kind)
    ranged = isinstance(action, RangedAttack)
    attack_strength = unit_type.ranged_strength if ranged else unit_type.melee_strength

    if action.target_kind == TargetKind.UNIT:
        target = state.units.view(action.target_id)
        target_type = state.rules.unit(target.kind)
        raw_target, raw_attacker = compute_damage(
            attack_strength,
            target_type.melee_strength
            + (state.rules.fortification_bonus if target.fortified else 0),
            ranged=ranged,
            rules=state.rules,
        )
        target_damage = round_damage(raw_target)
        attacker_damage = round_damage(raw_attacker)
        if (
            not ranged
            and state.rules.mutual_lethal_target_survives
            and target_damage >= target.hp
            and attacker_damage >= unit.hp
        ):
            target_damage = target.hp - 1
        target_loss = state.units.damage(target.id, target_damage)
        attacker_loss = 0 if ranged else state.units.damage(unit.id, attacker_damage)
        state.units.unit_movement_remaining[unit.id] = 0
        state.units.unit_attacked[unit.id] = True
        state.units.unit_fortified[unit.id] = False
        events: list[DamageEvent | DeathEvent | CaptureEvent | TerminalEvent] = [
            DamageEvent(
                action_id,
                TargetKind.UNIT,
                target.id,
                target_loss,
                target.hp,
                target.hp - target_loss,
            )
        ]
        if not state.units.view(target.id).alive:
            events.append(DeathEvent(action_id, target.id, target.position))
        if not ranged:
            events.append(
                DamageEvent(
                    action_id,
                    TargetKind.UNIT,
                    unit.id,
                    attacker_loss,
                    unit.hp,
                    unit.hp - attacker_loss,
                )
            )
            if not state.units.view(unit.id).alive:
                events.append(DeathEvent(action_id, unit.id, unit.position))
        return tuple(events)

    if action.target_kind != TargetKind.CITY:
        raise IllegalAction(action, "unsupported_target", "unknown attack target")

    city = state.cities.view(action.target_id)
    raw_city, raw_unit = compute_damage(
        attack_strength,
        state.city_defense_strength(city.id),
        ranged=ranged,
        rules=state.rules,
    )
    city_damage = round_damage(raw_city)
    unit_damage = round_damage(raw_unit)
    if (
        not ranged
        and state.rules.mutual_lethal_target_survives
        and city_damage >= city.hp
        and unit_damage >= unit.hp
    ):
        city_damage = max(0, city.hp - 1)
    city_loss = state.cities.damage(city.id, city_damage)
    unit_loss = 0 if ranged else state.units.damage(unit.id, unit_damage)
    state.units.unit_movement_remaining[unit.id] = 0
    state.units.unit_attacked[unit.id] = True
    state.units.unit_fortified[unit.id] = False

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
        garrison_id = state.unit_at(city.position)
        if garrison_id is not None:
            state.units.kill(garrison_id)
            events.append(DeathEvent(action_id, garrison_id, city.position))
        state.cities.capture(city.id)
        state.units.unit_position[unit.id] = city.position
        events.append(CaptureEvent(action_id, city.id, unit.id, city.position))
        if state.match_spec is None:
            state.outcome = Outcome.CITY_CAPTURED
            events.append(TerminalEvent(action_id, Outcome.CITY_CAPTURED))
    return tuple(events)
