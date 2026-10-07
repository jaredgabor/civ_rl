"""Public deterministic transition facade for the passive-city benchmark."""

from engine.actions import (
    Action,
    EndTurn,
    Event,
    HealEvent,
    IllegalAction,
    MeleeAttack,
    Move,
    RangedAttack,
    TerminalEvent,
    TurnEvent,
)
from engine.combat import resolve_attack
from engine.legal import legal_actions, require_legal_action
from engine.move_resolver import resolve_move
from engine.scenarios import ScenarioSpec
from engine.state import GameState, StateSnapshot
from engine.types import Outcome, Owner, TargetKind


class Game:
    """Single mutation gateway; each accepted action commits atomically."""

    def __init__(self, scenario: ScenarioSpec, seed: int = 0) -> None:
        self.scenario = scenario
        self.seed = seed
        self.state: GameState
        self._actions: list[Action]
        self._events: list[Event]
        self.reset()

    @property
    def actions(self) -> tuple[Action, ...]:
        return tuple(self._actions)

    @property
    def events(self) -> tuple[Event, ...]:
        return tuple(self._events)

    def reset(self, seed: int | None = None) -> StateSnapshot:
        """Rebuild the named setup; supplied seed becomes the reset default."""
        next_seed = self.seed if seed is None else seed
        next_state = self.scenario.build_state(seed=next_seed)
        self.seed = next_seed
        self.state = next_state
        self._actions = []
        self._events = []
        return self.snapshot()

    def snapshot(self) -> StateSnapshot:
        return self.state.snapshot()

    def legal_actions(self) -> tuple[Action, ...]:
        return legal_actions(self.state)

    def apply(self, action: Action) -> tuple[Event, ...]:
        """Validate first, resolve on a copy, then commit state and event history."""
        if not isinstance(action, (Move, MeleeAttack, RangedAttack, EndTurn)):
            raise IllegalAction(action, "wrong_type", "expected a typed v1 action")
        require_legal_action(self.state, action)
        working = self.state.copy()
        action_id = len(self._actions)
        if isinstance(action, Move):
            events: tuple[Event, ...] = (resolve_move(working, action, action_id),)
        elif isinstance(action, (MeleeAttack, RangedAttack)):
            events = resolve_attack(working, action, action_id)
            if working.outcome is None and not working.units.live_ids(Owner.ATTACKER):
                working.outcome = Outcome.ATTACKERS_DESTROYED
                events = (*events, TerminalEvent(action_id, working.outcome))
        else:
            events = self._end_turn(working, action_id)
        working.last_event = events[-1]
        working.validate()
        self.state = working
        self._actions.append(action)
        self._events.extend(events)
        return events

    def end_turn(self) -> tuple[Event, ...]:
        return self.apply(EndTurn(Owner.ATTACKER))

    @staticmethod
    def _end_turn(state: GameState, action_id: int) -> tuple[Event, ...]:
        events: list[Event] = []
        for unit_id in state.units.live_ids(Owner.ATTACKER):
            unit = state.units.view(unit_id)
            if not unit.moved and not unit.attacked:
                amount = state.units.heal(unit_id, state.rules.unit_heal)
                if amount:
                    events.append(
                        HealEvent(
                            action_id,
                            TargetKind.UNIT,
                            unit_id,
                            amount,
                            unit.hp,
                            unit.hp + amount,
                        )
                    )
        for city_id in state.cities.active_ids(Owner.DEFENDER):
            city = state.cities.view(city_id)
            amount = state.cities.heal(city_id, state.rules.city_heal)
            if amount:
                events.append(
                    HealEvent(
                        action_id,
                        TargetKind.CITY,
                        city_id,
                        amount,
                        city.hp,
                        city.hp + amount,
                    )
                )

        completed = state.turn
        if completed == state.turn_limit:
            state.outcome = Outcome.TURN_LIMIT
            events.append(TurnEvent(action_id, completed, None))
            events.append(TerminalEvent(action_id, Outcome.TURN_LIMIT))
        else:
            state.turn += 1
            state.units.begin_turn(Owner.ATTACKER)
            events.append(TurnEvent(action_id, completed, state.turn))
        return tuple(events)
