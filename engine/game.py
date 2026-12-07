"""Public deterministic transition facade for passive and defended cities."""

from engine.actions import (
    Action,
    EndTurn,
    Event,
    HealEvent,
    IllegalAction,
    MeleeAttack,
    Move,
    PhaseEvent,
    RangedAttack,
    TerminalEvent,
    TurnEvent,
)
from engine.combat import resolve_attack
from engine.legal import legal_actions, require_legal_action
from engine.matches import (
    MatchReason,
    MatchResult,
    MatchSpec,
    opponent,
    resolve_match_result,
)
from engine.move_resolver import resolve_move
from engine.scenarios import ScenarioSpec
from engine.state import GameState, StateSnapshot
from engine.types import Outcome, Owner, TargetKind


class Game:
    """Single mutation gateway; each accepted action commits atomically."""

    def __init__(self, scenario: ScenarioSpec | MatchSpec, seed: int = 0) -> None:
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

    @property
    def result(self):
        """General-match winner, reason and round, or None before termination."""
        return self.state.match_result

    @staticmethod
    def _finish_match(state: GameState, action_id: int, *, deadline: bool = False):
        result = resolve_match_result(state, deadline=deadline)
        if result is None:
            return ()
        state.match_result = result
        state.outcome = (
            Outcome.DRAW
            if result.winner is None
            else Outcome.ATTACKER_WIN
            if result.winner == Owner.ATTACKER
            else Outcome.DEFENDER_WIN
        )
        return (TerminalEvent(action_id, state.outcome),)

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
            if working.match_spec is not None:
                events = (*events, *self._finish_match(working, action_id))
            elif working.outcome is None and not working.units.live_ids(Owner.ATTACKER):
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
        return self.apply(EndTurn(self.state.active_owner))

    def terminate_action_limit(self) -> TerminalEvent:
        """Record a true draw after an environment's total-engine-action guard."""
        if self.state.match_spec is None or self.state.match_result is not None:
            raise ValueError("action guard needs a live general match")
        if not self._actions:
            raise ValueError("action guard needs an accepted action")
        working = self.state.copy()
        working.match_result = MatchResult(None, MatchReason.ACTION_LIMIT, working.turn)
        working.outcome = Outcome.DRAW
        event = TerminalEvent(len(self._actions) - 1, Outcome.DRAW)
        working.last_event = event
        working.validate()
        self.state = working
        self._events.append(event)
        return event

    @staticmethod
    def _end_turn(state: GameState, action_id: int) -> tuple[Event, ...]:
        events: list[Event] = []
        owner_ending = state.active_owner
        for unit_id in state.units.live_ids(owner_ending):
            unit = state.units.view(unit_id)
            if not unit.moved and not unit.attacked:
                if state.rules.fortification_bonus:
                    state.units.unit_fortified[unit_id] = True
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
        if state.match_spec is not None:
            return Game._end_match_phase(state, action_id, events)
        if owner_ending == Owner.ATTACKER and state.units.live_ids(Owner.DEFENDER):
            state.active_owner = Owner.DEFENDER
            state.units.begin_turn(Owner.DEFENDER)
            events.append(PhaseEvent(action_id, Owner.DEFENDER, state.turn))
            return tuple(events)

        if owner_ending == Owner.DEFENDER:
            state.active_owner = Owner.ATTACKER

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

    @staticmethod
    def _end_match_phase(
        state: GameState, action_id: int, events: list[Event]
    ) -> tuple[Event, ...]:
        assert state.match_spec is not None
        if state.active_owner == state.match_spec.initiative:
            state.active_owner = opponent(state.active_owner)
            state.units.begin_turn(state.active_owner)
            events.append(PhaseEvent(action_id, state.active_owner, state.turn))
            return tuple(events)
        for city_id in state.cities.active_ids():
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
            events.append(TurnEvent(action_id, completed, None))
            events.extend(Game._finish_match(state, action_id, deadline=True))
        else:
            state.turn += 1
            state.active_owner = state.match_spec.initiative
            state.units.begin_turn(state.active_owner)
            events.append(TurnEvent(action_id, completed, state.turn))
            events.append(PhaseEvent(action_id, state.active_owner, state.turn))
        return tuple(events)
