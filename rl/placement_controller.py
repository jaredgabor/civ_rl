"""Bounded, deterministic reference witness for open-map placement feasibility.

This controller verifies that a layout is solvable; it is not training data or
an optimal planner. Joint-position A* routes a slinger and at least one warrior
adjacent to the city, then legal engine actions bombard and capture it.
"""

import heapq
from itertools import count

from engine.actions import EndTurn, MeleeAttack, Move, RangedAttack
from engine.combat import compute_damage, round_damage
from engine.game import Game
from engine.map import HexMap, hex_distance
from engine.scenarios import ScenarioSpec
from engine.types import Coordinate, Outcome, Owner, TargetKind
from rl.placements import validate_family

MAX_SEARCH_EXPANSIONS = 10_000
MAX_WITNESS_ACTIONS = 140


class FeasibilityError(RuntimeError):
    """The bounded reference controller did not verify a win."""


def _route_to_attack_positions(
    scenario: ScenarioSpec, *, max_expansions: int
) -> tuple[Move, ...]:
    city = scenario.cities[0].position
    start = tuple(unit.position for unit in scenario.units)
    board = HexMap(6, 6)
    neighbors = {
        (row, col): tuple(board.get_neighbors(row, col))
        for row in range(6)
        for col in range(6)
    }

    def heuristic(state: tuple[Coordinate, ...]) -> int:
        slinger = max(0, hex_distance(state[2], city) - 1)
        warrior = min(max(0, hex_distance(state[i], city) - 1) for i in (0, 1))
        return slinger + warrior

    def goal(state: tuple[Coordinate, ...]) -> bool:
        return hex_distance(state[2], city) == 1 and any(
            hex_distance(state[i], city) == 1 for i in (0, 1)
        )

    frontier = [(heuristic(start), 0, 0, start)]
    serial = count(1)
    distance = {start: 0}
    parent: dict[tuple[Coordinate, ...], tuple[tuple[Coordinate, ...], Move]] = {}
    expanded = 0
    while frontier and expanded < max_expansions:
        _, steps, _, state = heapq.heappop(frontier)
        if steps != distance[state]:
            continue
        if goal(state):
            moves = []
            while state != start:
                previous, action = parent[state]
                moves.append(action)
                state = previous
            return tuple(reversed(moves))
        expanded += 1
        for unit_id in (2, 0, 1):
            source = state[unit_id]
            for destination in sorted(
                neighbors[source], key=lambda point: (hex_distance(point, city), point)
            ):
                if destination == city or destination in state:
                    continue
                successor = (*state[:unit_id], destination, *state[unit_id + 1 :])
                new_steps = steps + 1
                if new_steps >= distance.get(successor, MAX_WITNESS_ACTIONS + 1):
                    continue
                distance[successor] = new_steps
                parent[successor] = state, Move(unit_id, destination)
                heapq.heappush(
                    frontier,
                    (
                        new_steps + heuristic(successor),
                        new_steps,
                        next(serial),
                        successor,
                    ),
                )
    raise FeasibilityError(
        f"joint-position search did not find a route in {expanded} expansions"
    )


def verify_placement_win(
    scenario: ScenarioSpec,
    *,
    max_expansions: int = MAX_SEARCH_EXPANSIONS,
    max_actions: int = MAX_WITNESS_ACTIONS,
) -> Game:
    """Play a bounded witness through Game; raise unless melee capture occurs."""
    validate_family(scenario)
    if type(max_expansions) is not int or max_expansions <= 0:
        raise ValueError("max_expansions must be a positive integer")
    if type(max_actions) is not int or not 1 <= max_actions <= MAX_WITNESS_ACTIONS:
        raise ValueError("max_actions must be 1..140")
    route = _route_to_attack_positions(scenario, max_expansions=max_expansions)
    game = Game(scenario, seed=0)
    for action in route:
        while action not in game.legal_actions():
            if game.state.outcome is not None or len(game.actions) >= max_actions:
                raise FeasibilityError("route exceeded the turn/action limit")
            if game.state.units.view(action.unit_id).movement_remaining > 0:
                raise FeasibilityError(
                    "planned route became illegal while movement remained"
                )
            game.apply(EndTurn(Owner.ATTACKER))
        if len(game.actions) >= max_actions:
            raise FeasibilityError("route exceeded the action limit")
        game.apply(action)

    warrior_strength = game.state.rules.unit(
        game.state.units.view(0).kind
    ).melee_strength
    warrior_damage = round_damage(
        compute_damage(
            warrior_strength, game.state.rules.city_strength, rules=game.state.rules
        )[0]
    )
    while game.state.outcome is None and len(game.actions) < max_actions:
        legal = game.legal_actions()
        city_hp = game.state.cities.view(0).hp
        finishing = next(
            (
                action
                for unit_id in (0, 1)
                if (action := MeleeAttack(unit_id, TargetKind.CITY, 0)) in legal
            ),
            None,
        )
        slinger_shot = RangedAttack(2, TargetKind.CITY, 0)
        if city_hp <= warrior_damage and finishing is not None:
            game.apply(finishing)
        elif city_hp > warrior_damage and slinger_shot in legal:
            game.apply(slinger_shot)
        else:
            game.apply(EndTurn(Owner.ATTACKER))
    if game.state.outcome != Outcome.CITY_CAPTURED:
        raise FeasibilityError(
            f"reference controller ended with {game.state.outcome} after {len(game.actions)} actions"
        )
    return game
