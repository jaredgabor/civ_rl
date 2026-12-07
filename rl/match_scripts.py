"""Episode-scoped scripted opponents for either general-match seat."""

from __future__ import annotations

import random
from enum import Enum

from engine.actions import Action, EndTurn, MeleeAttack, Move, RangedAttack
from engine.game import Game
from engine.matches import MatchSpec, ObjectiveKind, opponent
from engine.types import Owner, TargetKind


class ScriptStyle(str, Enum):
    AGGRESSIVE = "aggressive"
    CAUTIOUS = "cautious"
    OBJECTIVE = "objective"


TRAINING_STYLES = tuple(ScriptStyle)
WITHHELD_STYLE = "cautious-heldout"


class ScriptedMatchOpponent:
    """One legal action at a time; the environment owns the phase driver."""

    def __init__(self, seed: int, style: ScriptStyle, *, heldout: bool = False) -> None:
        if type(seed) is not int or seed < 0 or not isinstance(style, ScriptStyle):
            raise ValueError("script needs a nonnegative seed and known style")
        if heldout and style != ScriptStyle.CAUTIOUS:
            raise ValueError("only the cautious script has a held-out parameterization")
        self.seed = seed
        self.style = style
        self.heldout = heldout
        self.rng = random.Random(seed ^ 0x5C1E)
        self._healing_phases = 0
        self.actions: list[Action] = []

    @property
    def label(self) -> str:
        return WITHHELD_STYLE if self.heldout else self.style.value

    def _pick(self, ranked: list[tuple[float, Action]]) -> Action | None:
        if not ranked:
            return None
        best = max(score for score, _ in ranked)
        return self.rng.choice([action for score, action in ranked if score == best])

    def _attack(
        self, game: Game, legal: tuple[Action, ...], owner: Owner
    ) -> Action | None:
        spec: MatchSpec = game.scenario
        objective = spec.objective(owner)
        ranked: list[tuple[float, Action]] = []
        for action in legal:
            if not isinstance(action, (MeleeAttack, RangedAttack)):
                continue
            if action.target_kind == TargetKind.UNIT:
                target = game.state.units.view(action.target_id)
                score = 100.0 - target.hp
                if (
                    self.style == ScriptStyle.OBJECTIVE
                    and objective.kind == ObjectiveKind.DEFEND_CITY
                ):
                    city = game.state.cities.view(objective.target_city_id)
                    score += (
                        35
                        if game.state.map.distance(target.position, city.position) <= 1
                        else 0
                    )
                if (
                    self.style == ScriptStyle.OBJECTIVE
                    and objective.kind == ObjectiveKind.CAPTURE_CITY
                ):
                    score -= 20
            else:
                if (
                    objective.kind != ObjectiveKind.CAPTURE_CITY
                    or action.target_id != objective.target_city_id
                ):
                    continue
                city = game.state.cities.view(action.target_id)
                score = 70.0 - city.hp
                if self.style == ScriptStyle.OBJECTIVE:
                    score += 80
            ranked.append((score, action))
        return self._pick(ranked)

    def _goals(self, game: Game, owner: Owner) -> tuple[tuple[int, int], ...]:
        spec: MatchSpec = game.scenario
        objective = spec.objective(owner)
        enemy_positions = tuple(
            game.state.units.view(unit_id).position
            for unit_id in game.state.units.live_ids(opponent(owner))
        )
        if objective.kind == ObjectiveKind.CAPTURE_CITY:
            return (game.state.cities.view(objective.target_city_id).position,)
        if (
            objective.kind == ObjectiveKind.DEFEND_CITY
            and self.style == ScriptStyle.OBJECTIVE
        ):
            city = game.state.cities.view(objective.target_city_id)
            threats = tuple(
                position
                for position in enemy_positions
                if game.state.map.distance(position, city.position) <= 2
            )
            return threats or (city.position,)
        return enemy_positions

    def _move(self, game: Game, legal: tuple[Action, ...], owner: Owner) -> Move | None:
        objective = game.scenario.objective(owner)
        enemies = self._goals(game, owner)
        if not enemies:
            return None
        ranked: list[tuple[float, Action]] = []
        for action in legal:
            if not isinstance(action, Move):
                continue
            unit = game.state.units.view(action.unit_id)
            current = min(
                game.state.map.distance(unit.position, goal) for goal in enemies
            )
            after = min(
                game.state.map.distance(action.destination, goal) for goal in enemies
            )
            if (
                objective.kind == ObjectiveKind.SURVIVE
                and self.style == ScriptStyle.OBJECTIVE
            ):
                if current > 3 or after <= current:
                    continue
                score = after - current
            else:
                if after >= current:
                    continue
                score = current - after
                if (
                    self.style == ScriptStyle.OBJECTIVE
                    and objective.kind == ObjectiveKind.DEFEND_CITY
                ):
                    city = game.state.cities.view(objective.target_city_id)
                    if game.state.map.distance(action.destination, city.position) > 2:
                        continue
            # Prefer progress from the unit with the best immediate opportunity,
            # but preserve seeded variety among equivalent legal moves.
            ranked.append((score * 10.0 - after * 0.01, action))
        choice = self._pick(ranked)
        return choice if isinstance(choice, Move) else None

    def choose_action(self, game: Game) -> Action:
        if not isinstance(game.scenario, MatchSpec) or game.result is not None:
            raise ValueError("script requires a live general match")
        owner = game.state.active_owner
        legal = game.legal_actions()
        if not legal:
            raise ValueError("script has no legal action")
        objective = game.scenario.objective(owner)
        end = EndTurn(owner)
        if self.style == ScriptStyle.CAUTIOUS:
            threshold = 0.65 if self.heldout else 0.80
            wait_limit = 2 if self.heldout else 3
            wounded = any(
                game.state.units.view(unit_id).hp
                / game.state.units.view(unit_id).max_hp
                < threshold
                for unit_id in game.state.units.live_ids(owner)
            )
            if wounded and self._healing_phases < wait_limit:
                self._healing_phases += 1
                self.actions.append(end)
                return end
            if not wounded:
                self._healing_phases = 0
        if (
            objective.kind == ObjectiveKind.SURVIVE
            and self.style == ScriptStyle.OBJECTIVE
        ):
            move = self._move(game, legal, owner)
            attack = self._attack(game, legal, owner)
            choice = move or attack or end
        else:
            attack = self._attack(game, legal, owner)
            move = self._move(game, legal, owner)
            choice = attack or move or end
        if choice not in legal:
            raise RuntimeError("general-match script produced an illegal action")
        self.actions.append(choice)
        return choice
