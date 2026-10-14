"""Turn-aware path costs and bounded joint routing for terrain witnesses."""

import heapq
from collections import deque
from itertools import count

from engine.actions import EndTurn, Move
from engine.map import HexMap, hex_distance
from engine.rules import Ruleset
from engine.scenarios import ScenarioSpec
from engine.types import Coordinate, Owner, UnitKind


def _movement_after(
    board: HexMap,
    source: Coordinate,
    destination: Coordinate,
    movement_remaining: int,
    base_movement: int,
    river_surcharge: int,
) -> int | None:
    """Mirror the engine's movement quote for an un-attacked routing unit."""
    entry_cost = board.movement_cost(destination)
    if entry_cost is None:
        return None
    river = board.edge_has_river(source, destination)
    cost = entry_cost + (river_surcharge if river else 0)
    if cost <= movement_remaining:
        return movement_remaining - cost
    if river and movement_remaining == base_movement:
        return 0
    return None


def minimum_approach_actions(
    board: HexMap,
    start: Coordinate,
    city: Coordinate,
    *,
    movement: int,
    river_surcharge: int,
) -> int | None:
    """Minimum Move/EndTurn actions needed to reach the city's attack ring."""
    if hex_distance(start, city) == 1:
        return 0
    initial = (start, movement)
    queue = deque([initial])
    distances = {initial: 0}
    while queue:
        position, remaining = queue.popleft()
        distance = distances[(position, remaining)]
        for destination in sorted(board.get_neighbors(*position)):
            if destination == city:
                continue
            after = _movement_after(
                board,
                position,
                destination,
                remaining,
                movement,
                river_surcharge,
            )
            if after is None:
                continue
            if hex_distance(destination, city) == 1:
                return distance + 1
            state = (destination, after)
            if state not in distances:
                distances[state] = distance + 1
                queue.append(state)
        if remaining != movement:
            state = (position, movement)
            if state not in distances:
                distances[state] = distance + 1
                queue.append(state)
    return None


def approach_costs(
    board: HexMap,
    positions: tuple[Coordinate, Coordinate, Coordinate],
    city: Coordinate,
    rules: Ruleset,
) -> tuple[int | None, ...]:
    kinds = (UnitKind.WARRIOR, UnitKind.WARRIOR, UnitKind.SLINGER)
    return tuple(
        minimum_approach_actions(
            board,
            position,
            city,
            movement=rules.unit(kind).movement,
            river_surcharge=rules.river_surcharge,
        )
        for position, kind in zip(positions, kinds, strict=True)
    )


def route_attackers(
    scenario: ScenarioSpec, *, max_expansions: int
) -> tuple[Move | EndTurn, ...]:
    """Joint-position A* for a slinger and at least one warrior attack position."""
    board = scenario.build_state(seed=0).map
    positions = tuple(unit.position for unit in scenario.units)
    if len(positions) != 3:
        raise ValueError("terrain router requires exactly three units")
    city = scenario.cities[0].position
    movement = tuple(scenario.rules.unit(unit.kind).movement for unit in scenario.units)
    start = (positions, movement)

    def goal(state) -> bool:
        points, _ = state
        return hex_distance(points[2], city) == 1 and any(
            hex_distance(points[index], city) == 1 for index in (0, 1)
        )

    def heuristic(state) -> int:
        points, _ = state
        slinger = max(0, hex_distance(points[2], city) - 1)
        warrior = min(max(0, hex_distance(points[index], city) - 1) for index in (0, 1))
        return slinger + warrior

    if goal(start):
        return ()
    frontier = [(heuristic(start), 0, 0, start)]
    serial = count(1)
    distances = {start: 0}
    parents: dict[object, tuple[object, Move | EndTurn]] = {}
    expanded = 0
    while frontier and expanded < max_expansions:
        _, actions, _, state = heapq.heappop(frontier)
        if actions != distances[state]:
            continue
        if goal(state):
            route = []
            while state != start:
                previous, action = parents[state]
                route.append(action)
                state = previous
            return tuple(reversed(route))
        expanded += 1
        points, remaining = state
        for unit_id in (2, 0, 1):
            source = points[unit_id]
            for destination in sorted(
                board.get_neighbors(*source),
                key=lambda point: (hex_distance(point, city), point),
            ):
                if destination == city or destination in points:
                    continue
                after = _movement_after(
                    board,
                    source,
                    destination,
                    remaining[unit_id],
                    movement[unit_id],
                    scenario.rules.river_surcharge,
                )
                if after is None:
                    continue
                next_points = (
                    *points[:unit_id],
                    destination,
                    *points[unit_id + 1 :],
                )
                next_remaining = (
                    *remaining[:unit_id],
                    after,
                    *remaining[unit_id + 1 :],
                )
                successor = (next_points, next_remaining)
                next_actions = actions + 1
                if next_actions >= distances.get(successor, 10**9):
                    continue
                distances[successor] = next_actions
                parents[successor] = state, Move(unit_id, destination)
                heapq.heappush(
                    frontier,
                    (
                        next_actions + heuristic(successor),
                        next_actions,
                        next(serial),
                        successor,
                    ),
                )
        if any(remaining[index] != movement[index] for index in range(len(remaining))):
            successor = (points, movement)
            next_actions = actions + 1
            if next_actions < distances.get(successor, 10**9):
                distances[successor] = next_actions
                action = EndTurn(Owner.ATTACKER)
                parents[successor] = state, action
                heapq.heappush(
                    frontier,
                    (
                        next_actions + heuristic(successor),
                        next_actions,
                        next(serial),
                        successor,
                    ),
                )
    raise RuntimeError(f"joint terrain route exceeded {expanded} expansions")
