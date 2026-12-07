"""One-hex movement transition, used by the future Game facade."""

from engine.actions import IllegalAction, Move, MoveEvent
from engine.legal import require_legal_action
from engine.movement import movement_quote
from engine.state import GameState


def resolve_move(state: GameState, action: Move, action_id: int) -> MoveEvent:
    """Apply one legal move and return its audit event.

    All rejection checks occur before touching mutable arrays. The shared
    movement quote is the sole source for terrain and river MP accounting.
    """
    if not isinstance(action, Move):
        raise IllegalAction(action, "wrong_type", "expected Move")
    if type(action_id) is not int or action_id < 0:
        raise ValueError("action_id must be a nonnegative integer")
    require_legal_action(state, action)
    quote = movement_quote(state, action.unit_id, action.destination)
    assert quote is not None  # Same pure rule used by legal-action discovery.
    unit = state.units.view(action.unit_id)
    state.units.unit_position[action.unit_id] = action.destination
    state.units.unit_movement_remaining[action.unit_id] = quote.remaining_after
    state.units.unit_moved[action.unit_id] = True
    state.units.unit_fortified[action.unit_id] = False
    return MoveEvent(
        action_id=action_id,
        unit_id=action.unit_id,
        source=unit.position,
        destination=action.destination,
        cost=quote.cost,
        movement_before=unit.movement_remaining,
        movement_after=quote.remaining_after,
    )
