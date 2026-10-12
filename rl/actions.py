"""Fixed v1 catalog: three unit blocks of 38 actions and global EndTurn."""

import numpy as np

from engine.actions import Action, EndTurn, MeleeAttack, Move, RangedAttack
from engine.game import Game
from engine.types import Owner, TargetKind

UNIT_SLOTS = 3
BOARD_SIZE = 6
UNIT_BLOCK_SIZE = 38
END_TURN_ID = 114
ACTION_COUNT = 115

ACTION_CATALOG: tuple[Action, ...] = tuple(
    action
    for unit_id in range(UNIT_SLOTS)
    for action in (
        *(Move(unit_id, (row, col)) for row in range(6) for col in range(6)),
        MeleeAttack(unit_id, TargetKind.CITY, 0),
        RangedAttack(unit_id, TargetKind.CITY, 0),
    )
) + (EndTurn(Owner.ATTACKER),)
_ACTION_IDS = {action: index for index, action in enumerate(ACTION_CATALOG)}


def normalize_action_id(action_id: object) -> int:
    if (
        isinstance(action_id, (bool, np.bool_))
        or not isinstance(action_id, (int, np.integer))
        or not 0 <= action_id < ACTION_COUNT
    ):
        raise ValueError(f"action ID must be an integer in [0, {ACTION_COUNT})")
    return int(action_id)


def decode_action(action_id: object) -> Action:
    return ACTION_CATALOG[normalize_action_id(action_id)]


def encode_action(action: Action) -> int:
    if type(action) is EndTurn:
        valid = isinstance(action.owner, Owner)
    elif type(action) in (Move, MeleeAttack, RangedAttack):
        valid = type(action.unit_id) is int
        if isinstance(action, Move):
            valid = (
                valid
                and type(action.destination) is tuple
                and len(action.destination) == 2
            )
            valid = valid and all(type(value) is int for value in action.destination)
        else:
            valid = (
                valid
                and isinstance(action.target_kind, TargetKind)
                and type(action.target_id) is int
            )
    else:
        valid = False
    if valid:
        try:
            return _ACTION_IDS[action]
        except KeyError:
            pass
    raise ValueError(f"action is outside the v1 catalog: {action!r}")


def action_mask(game: Game) -> np.ndarray:
    """Engine legality is the only source of mask truth."""
    mask = np.zeros(ACTION_COUNT, dtype=np.bool_)
    for action in game.legal_actions():
        mask[encode_action(action)] = True
    return mask
