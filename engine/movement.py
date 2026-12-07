"""Pure one-hex movement quote shared by discovery and the later resolver."""

from dataclasses import dataclass

from engine.state import GameState
from engine.types import Coordinate


@dataclass(frozen=True, slots=True)
class MovementQuote:
    cost: int
    remaining_after: int
    full_movement_river_crossing: bool


def movement_quote(
    state: GameState, unit_id: int, destination: Coordinate
) -> MovementQuote | None:
    """Return a legal move's nominal cost/result without changing the state.

    A river edge adds the ruleset surcharge. If that exceeds available MP, a
    unit still crosses when it starts the move at full base MP, ending at zero.
    """
    if state.outcome is not None:
        return None
    if type(unit_id) is not int or unit_id not in state.units.live_ids(
        state.active_owner
    ):
        return None
    unit = state.units.view(unit_id)
    try:
        if not state.map.are_neighbors(unit.position, destination):
            return None
        entry_cost = state.map.movement_cost(destination)
    except (TypeError, ValueError):
        return None
    if entry_cost is None or state.unit_at(destination) is not None:
        return None
    city_id = state.city_at(destination)
    if city_id is not None and state.cities.view(city_id).owner != state.active_owner:
        return None
    river = state.map.edge_has_river(unit.position, destination)
    cost = entry_cost + (state.rules.river_surcharge if river else 0)
    if unit.movement_remaining >= cost:
        return MovementQuote(cost, unit.movement_remaining - cost, False)
    base_movement = state.rules.unit(unit.kind).movement
    if river and not unit.moved and unit.movement_remaining == base_movement:
        return MovementQuote(cost, 0, True)
    return None
