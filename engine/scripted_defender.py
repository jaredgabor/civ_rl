"""Seeded scripted defender policies and a bounded turn driver."""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from heapq import heappop, heappush

from engine.actions import Action, EndTurn, MeleeAttack, Move, RangedAttack
from engine.game import Game
from engine.movement import movement_quote
from engine.types import Coordinate, Owner, TargetKind
from engine.visibility import has_line_of_sight


class DefenderPolicy(str, Enum):
    AGGRESSIVE = "aggressive"
    DEFENSIVE = "defensive"
    PASSIVE = "passive"
    HEAL_UNTIL_FULL = "heal_until_full"


LEGACY_DEFENDER_POLICIES = (
    DefenderPolicy.AGGRESSIVE,
    DefenderPolicy.DEFENSIVE,
    DefenderPolicy.PASSIVE,
)


@dataclass(frozen=True, slots=True)
class DefenderPhaseResult:
    seed: int
    policy: DefenderPolicy
    actions: tuple[Action, ...]


def sample_defender_policy(seed: int) -> DefenderPolicy:
    """Choose one of the original three policies uniformly and reproducibly."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    return random.Random(seed).choice(LEGACY_DEFENDER_POLICIES)


def _unit_attacks(game: Game) -> tuple[MeleeAttack | RangedAttack, ...]:
    return tuple(
        action
        for action in game.legal_actions()
        if isinstance(action, (MeleeAttack, RangedAttack))
        and action.target_kind == TargetKind.UNIT
    )


def _lowest_hp_attack(
    game: Game,
    attacks: tuple[MeleeAttack | RangedAttack, ...],
    *,
    city_id: int | None = None,
    require_lower_hp: int | None = None,
) -> MeleeAttack | RangedAttack | None:
    city = None if city_id is None else game.state.cities.view(city_id)
    targets = []
    for action in attacks:
        target = game.state.units.view(action.target_id)
        if (
            city is not None
            and game.state.map.distance(target.position, city.position) != 1
        ):
            continue
        if require_lower_hp is not None and target.hp >= require_lower_hp:
            continue
        targets.append((target.hp, target.id, action))
    return None if not targets else min(targets, key=lambda item: (item[0], item[1]))[2]


def _goal_distances(
    game: Game, goals: set[Coordinate], mover_id: int
) -> dict[Coordinate, int]:
    """Shortest passable hex path costs, allowing the mover's own city tile."""
    state = game.state
    mover = state.units.view(mover_id)
    blocked = {
        state.units.view(unit_id).position
        for unit_id in state.units.live_ids()
        if unit_id != mover_id
    }
    distances: dict[Coordinate, int] = {}
    queue: list[tuple[int, Coordinate]] = []
    for goal in goals:
        if goal in blocked or not state.map.in_bounds(*goal):
            continue
        if state.map.movement_cost(goal) is None:
            continue
        city_id = state.city_at(goal)
        if city_id is not None and state.cities.view(city_id).owner != mover.owner:
            continue
        distances[goal] = 0
        heappush(queue, (0, goal))
    while queue:
        cost, position = heappop(queue)
        if cost != distances[position]:
            continue
        entry_cost = state.map.movement_cost(position)
        assert entry_cost is not None  # Every queued tile passed the passability check.
        for neighbor in state.map.get_neighbors(*position):
            if neighbor in blocked:
                continue
            city_id = state.city_at(neighbor)
            if city_id is not None and state.cities.view(city_id).owner != mover.owner:
                continue
            if state.map.movement_cost(neighbor) is None:
                continue
            # Walking from `neighbor` toward a goal enters `position`.
            edge_cost = entry_cost + (
                state.rules.river_surcharge
                if state.map.edge_has_river(position, neighbor)
                else 0
            )
            candidate = cost + edge_cost
            if candidate < distances.get(neighbor, candidate + 1):
                distances[neighbor] = candidate
                heappush(queue, (candidate, neighbor))
    return distances


def _move_toward(
    game: Game, unit_id: int, goals: set[Coordinate], rng: random.Random
) -> Move | None:
    legal_moves = tuple(
        action
        for action in game.legal_actions()
        if isinstance(action, Move) and action.unit_id == unit_id
    )
    if not legal_moves:
        return None
    distances = _goal_distances(game, goals, unit_id)
    current_distance = distances.get(game.state.units.view(unit_id).position)
    if current_distance is None or current_distance == 0:
        return None
    ranked: list[tuple[int, Move]] = []
    for action in legal_moves:
        quote = movement_quote(game.state, unit_id, action.destination)
        if quote is None:
            continue
        remaining = distances.get(action.destination)
        if remaining is not None and remaining < current_distance:
            ranked.append((quote.cost + remaining, action))
    if not ranked:
        return None
    best_cost = min(cost for cost, _ in ranked)
    best_moves = sorted(
        (action for cost, action in ranked if cost == best_cost),
        key=lambda action: action.destination,
    )
    return rng.choice(best_moves)


def _choose_action(game: Game, policy: DefenderPolicy, rng: random.Random) -> Action:
    state = game.state
    defenders = state.units.live_ids(Owner.DEFENDER)
    if not defenders:
        return EndTurn(Owner.DEFENDER)
    attacks = _unit_attacks(game)

    if policy == DefenderPolicy.AGGRESSIVE:
        attack = _lowest_hp_attack(game, attacks)
        if attack is not None:
            return attack
        unit_id = defenders[0]
        unit = state.units.view(unit_id)
        enemy_positions = [
            state.units.view(unit_id).position
            for unit_id in state.units.live_ids(Owner.ATTACKER)
        ]
        if not enemy_positions:
            return EndTurn(Owner.DEFENDER)
        nearest_distance = min(
            state.map.distance(unit.position, position) for position in enemy_positions
        )
        nearest = [
            position
            for position in enemy_positions
            if state.map.distance(unit.position, position) == nearest_distance
        ]
        unit_type = state.rules.unit(unit.kind)
        attack_distance = max(1, unit_type.attack_range)
        goals = {
            (row, col)
            for row in range(state.map.height)
            for col in range(state.map.width)
            if state.map.movement_cost((row, col)) is not None
            and state.unit_at((row, col)) in (None, unit_id)
            and any(
                1 <= state.map.distance((row, col), enemy) <= attack_distance
                and (
                    state.map.distance((row, col), enemy) < 2
                    or has_line_of_sight(state.map, (row, col), enemy)
                )
                for enemy in nearest
            )
        }
        move = _move_toward(game, unit_id, goals, rng)
        return EndTurn(Owner.DEFENDER) if move is None else move

    if policy == DefenderPolicy.HEAL_UNTIL_FULL:
        # Staying put heals at EndTurn. This policy deliberately refuses to
        # initiate combat while any defending unit is wounded.
        if any(
            state.units.view(unit_id).hp < state.units.view(unit_id).max_hp
            for unit_id in defenders
        ):
            return EndTurn(Owner.DEFENDER)
        attack = _lowest_hp_attack(game, attacks)
        return EndTurn(Owner.DEFENDER) if attack is None else attack

    city_id = state.cities.active_ids(Owner.DEFENDER)[0]
    city = state.cities.view(city_id)
    if policy == DefenderPolicy.DEFENSIVE:
        unit_id = defenders[0]
        if state.unit_at(city.position) != unit_id:
            move = _move_toward(game, unit_id, {city.position}, rng)
            return EndTurn(Owner.DEFENDER) if move is None else move
        defender_hp = state.units.view(unit_id).hp
        attack = _lowest_hp_attack(
            game,
            attacks,
            city_id=city_id,
            require_lower_hp=defender_hp,
        )
        return EndTurn(Owner.DEFENDER) if attack is None else attack

    attack = _lowest_hp_attack(game, attacks, city_id=city_id)
    return EndTurn(Owner.DEFENDER) if attack is None else attack


class ScriptedDefender:
    """Episode-scoped controller; construct a new instance after each reset."""

    def __init__(
        self,
        seed: int,
        policy: DefenderPolicy | None = None,
        *,
        max_actions: int = 128,
    ) -> None:
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if policy is not None and not isinstance(policy, DefenderPolicy):
            raise ValueError("policy must be a DefenderPolicy")
        if type(max_actions) is not int or max_actions <= 0:
            raise ValueError("max_actions must be a positive integer")
        self.seed = seed
        self.policy = sample_defender_policy(seed) if policy is None else policy
        self.max_actions = max_actions
        self._path_rng = random.Random(seed ^ 0xD03)
        self._actions: list[Action] = []

    @property
    def actions(self) -> tuple[Action, ...]:
        """Defender actions applied across all phases of this episode."""
        return tuple(self._actions)

    def run_phase(self, game: Game) -> DefenderPhaseResult:
        """Apply legal defender actions until EndTurn or a terminal outcome."""
        if game.state.active_owner != Owner.DEFENDER or game.state.outcome is not None:
            return DefenderPhaseResult(self.seed, self.policy, ())

        applied: list[Action] = []
        for _ in range(self.max_actions):
            if (
                game.state.outcome is not None
                or game.state.active_owner != Owner.DEFENDER
            ):
                break
            action = _choose_action(game, self.policy, self._path_rng)
            if action not in game.legal_actions():
                raise RuntimeError(
                    f"scripted defender selected illegal action: {action!r}"
                )
            game.apply(action)
            applied.append(action)
            self._actions.append(action)
            if isinstance(action, EndTurn):
                break
        else:
            raise RuntimeError("scripted defender exceeded its action limit")
        return DefenderPhaseResult(self.seed, self.policy, tuple(applied))


def run_scripted_defender_phase(
    game: Game,
    policy: DefenderPolicy | None = None,
    *,
    max_actions: int = 128,
) -> DefenderPhaseResult:
    """One-phase convenience wrapper; use ScriptedDefender for an episode."""
    return ScriptedDefender(game.seed, policy, max_actions=max_actions).run_phase(game)
