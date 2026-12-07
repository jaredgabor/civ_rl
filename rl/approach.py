"""Static terrain-aware approach distances for city-capture reward shaping."""

from functools import lru_cache
from heapq import heappop, heappush

from engine.map import HexMap
from engine.rules import STANDARD_RULES, Ruleset
from engine.state import StateSnapshot
from engine.types import Coordinate, Owner


@lru_cache(maxsize=256)
def _approach_costs(
    terrain: tuple[tuple[int, ...], ...],
    features: tuple[tuple[int, ...], ...],
    rivers: tuple[tuple[Coordinate, Coordinate], ...],
    city_position: Coordinate,
    blocked_city_positions: tuple[Coordinate, ...],
    river_surcharge: int,
    movement: int,
) -> dict[Coordinate, int]:
    board = HexMap(len(terrain[0]), len(terrain), terrain, features, rivers)
    costs: dict[Coordinate, int] = {}
    frontier: list[tuple[int, Coordinate]] = []
    for tile in board.get_neighbors(*city_position):
        if board.is_passable(tile) and tile not in blocked_city_positions:
            costs[tile] = 0
            heappush(frontier, (0, tile))
    while frontier:
        cost, destination = heappop(frontier)
        if cost != costs[destination]:
            continue
        entry = board.movement_cost(destination)
        assert entry is not None
        for source in board.get_neighbors(*destination):
            if not board.is_passable(source) or source in blocked_city_positions:
                continue
            crossing = board.edge_has_river(source, destination)
            nominal = entry + (river_surcharge if crossing else 0)
            # A river move costing more than base MP consumes a full turn's MP.
            edge = min(nominal, movement) if crossing else nominal
            proposal = cost + edge
            if proposal < costs.get(source, 10**9):
                costs[source] = proposal
                heappush(frontier, (proposal, source))
    return costs


def approach_progress(
    snapshot: StateSnapshot,
    *,
    rules: Ruleset = STANDARD_RULES,
    objective_city_id: int | None = None,
) -> float:
    """Mean live-attacker approach score; dead units keep their roster slot.

    A designated city uses that ID. Otherwise each attacker approaches its
    closest active enemy city. Static routes ignore temporary unit occupancy.
    """
    attackers = [unit for unit in snapshot.units if unit.owner == Owner.ATTACKER]
    if not attackers:
        return 0.0
    cities = [
        city
        for city in snapshot.cities
        if city.owner == Owner.DEFENDER
        and city.active
        and (objective_city_id is None or city.id == objective_city_id)
    ]
    if not cities:
        return 0.0
    total = 0.0
    blocked_city_positions = tuple(
        sorted(city.position for city in snapshot.cities if city.active)
    )
    for unit in attackers:
        if not unit.alive:
            continue
        movement = rules.unit(unit.kind).movement
        costs = (
            _approach_costs(
                snapshot.terrain,
                snapshot.features,
                snapshot.rivers,
                city.position,
                blocked_city_positions,
                rules.river_surcharge,
                movement,
            ).get(unit.position)
            for city in cities
        )
        reachable = [cost for cost in costs if cost is not None]
        if reachable:
            total += 4.0 / (4.0 + min(reachable))
    return total / len(attackers)
