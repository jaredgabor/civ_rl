"""Versioned dynamic action identity and observable candidate descriptors."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from engine.actions import Action, EndTurn, MeleeAttack, Move, RangedAttack
from engine.game import Game
from engine.map import offset_to_cube
from engine.movement import movement_quote
from engine.state import GameState
from engine.types import Feature, Owner, TargetKind, Terrain
from replay.codec import canonical_json, encode_snapshot

DESCRIPTOR_VERSION = 1
ACTION_KEY_VERSION = 1
CANDIDATE_ORDER_VERSION = 1
CANDIDATE_SNAPSHOT_VERSION = 1
OUTER_OBSERVATION_VERSION = 4
CANDIDATE_ACTION_VERSION = 2
DEFAULT_CANDIDATE_CAPACITY = 256
DESCRIPTOR_SIZE = 42
ACTION_KEY_SIZE = 7
MAX_UNIT_ID = 19
MAX_CITY_ID = 9
MAP_SIZE = 6
MAX_HEX_DISTANCE = 8
MAX_MOVE_COST = 4

MOVE_CODE = 1
MELEE_CODE = 2
RANGED_CODE = 3
END_TURN_CODE = 4

SUBJECT_NONE = 0
SUBJECT_TILE = 1
SUBJECT_UNIT = 2
SUBJECT_CITY = 3

ABSENT = -1
ActionKey = tuple[int, int, int, int, int, int, int]


def _bounded_id(value: object, maximum: int, label: str) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{label} must be an integer in [0, {maximum}]")
    return value


def _target_code(kind: TargetKind) -> int:
    if kind == TargetKind.UNIT:
        return SUBJECT_UNIT
    if kind == TargetKind.CITY:
        return SUBJECT_CITY
    raise ValueError(f"unsupported target kind: {kind!r}")


def action_key(action: Action) -> ActionKey:
    """Encode a typed action without relying on the legacy fixed catalog."""
    if type(action) is Move:
        unit_id = _bounded_id(action.unit_id, MAX_UNIT_ID, "unit ID")
        if (
            type(action.destination) is not tuple
            or len(action.destination) != 2
            or any(
                type(value) is not int or not 0 <= value < MAP_SIZE
                for value in action.destination
            )
        ):
            raise ValueError("move destination must be a 6x6 coordinate")
        return (
            MOVE_CODE,
            unit_id,
            ABSENT,
            SUBJECT_TILE,
            ABSENT,
            *action.destination,
        )
    if type(action) in (MeleeAttack, RangedAttack):
        unit_id = _bounded_id(action.unit_id, MAX_UNIT_ID, "unit ID")
        if not isinstance(action.target_kind, TargetKind):
            raise ValueError("attack target kind must be a TargetKind")
        subject_code = _target_code(action.target_kind)
        maximum = MAX_UNIT_ID if subject_code == SUBJECT_UNIT else MAX_CITY_ID
        target_id = _bounded_id(action.target_id, maximum, "target ID")
        return (
            MELEE_CODE if type(action) is MeleeAttack else RANGED_CODE,
            unit_id,
            ABSENT,
            subject_code,
            target_id,
            ABSENT,
            ABSENT,
        )
    if type(action) is EndTurn:
        if not isinstance(action.owner, Owner):
            raise ValueError("EndTurn owner must be an Owner")
        return (
            END_TURN_CODE,
            ABSENT,
            int(action.owner),
            SUBJECT_NONE,
            ABSENT,
            ABSENT,
            ABSENT,
        )
    raise ValueError(f"unsupported typed action: {action!r}")


def action_from_key(key: object) -> Action:
    """Decode an exact v1 key and reject noncanonical or overflowed fields."""
    if (
        type(key) not in (tuple, list)
        or len(key) != ACTION_KEY_SIZE
        or any(type(value) is not int for value in key)
    ):
        raise ValueError("action key must contain exactly seven Python integers")
    values = tuple(key)
    kind, actor, owner, subject, target, row, col = values
    if kind == MOVE_CODE:
        action: Action = Move(
            _bounded_id(actor, MAX_UNIT_ID, "unit ID"),
            (
                _bounded_id(row, MAP_SIZE - 1, "destination row"),
                _bounded_id(col, MAP_SIZE - 1, "destination col"),
            ),
        )
    elif kind in (MELEE_CODE, RANGED_CODE):
        if subject not in (SUBJECT_UNIT, SUBJECT_CITY):
            raise ValueError("attack key must target a unit or city")
        target_kind = TargetKind.UNIT if subject == SUBJECT_UNIT else TargetKind.CITY
        maximum = MAX_UNIT_ID if subject == SUBJECT_UNIT else MAX_CITY_ID
        cls = MeleeAttack if kind == MELEE_CODE else RangedAttack
        action = cls(
            _bounded_id(actor, MAX_UNIT_ID, "unit ID"),
            target_kind,
            _bounded_id(target, maximum, "target ID"),
        )
    elif kind == END_TURN_CODE:
        try:
            action = EndTurn(Owner(owner))
        except (TypeError, ValueError) as exc:
            raise ValueError("EndTurn key has an invalid owner") from exc
    else:
        raise ValueError(f"unknown action-key kind: {kind!r}")
    if action_key(action) != values:
        raise ValueError("action key contains noncanonical fields")
    return action


def audit_candidate_steps(record, steps: object) -> None:
    """Rebuild saved decision lists using only an engine replay and sidecar rows."""
    if not isinstance(steps, list) or len(steps) != len(record.actions):
        raise ValueError("candidate sidecar step count differs from replay")
    game = Game(record.scenario, seed=record.seed)
    for index, (saved, action) in enumerate(zip(steps, record.actions)):
        decision = build_candidate_snapshot(
            game,
            episode_identity=saved["candidate_episode_identity"],
            action_count=index,
        )
        candidate_index = saved["candidate_index"]
        if (
            decision.decision_digest != saved["candidate_list_digest"]
            or decision.candidate_count != saved["candidate_count"]
            or list(decision.action_keys[candidate_index]) != saved["typed_action_key"]
            or decision.actions[candidate_index] != action
        ):
            raise ValueError(f"candidate sidecar mapping differs at step {index}")
        game.apply(action)
    if game.snapshot() != record.final_snapshot:
        raise ValueError("candidate sidecar replay ended in a different state")


def _relative_owner(owner: Owner, active_owner: Owner) -> tuple[float, float]:
    return (float(owner == active_owner), float(owner != active_owner))


def _coordinate_features(position: tuple[int, int]) -> tuple[float, float]:
    return position[0] / (MAP_SIZE - 1), position[1] / (MAP_SIZE - 1)


def _relationship(
    actor_position: tuple[int, int], subject_position: tuple[int, int]
) -> tuple[float, float, float, float, float]:
    actor_cube = offset_to_cube(*actor_position)
    subject_cube = offset_to_cube(*subject_position)
    delta = tuple(subject_cube[index] - actor_cube[index] for index in range(3))
    distance = max(abs(value) for value in delta)
    return (
        1.0,
        *(value / MAX_HEX_DISTANCE for value in delta),
        distance / MAX_HEX_DISTANCE,
    )


def candidate_descriptor(state: GameState, action: Action) -> np.ndarray:
    """Encode one legal candidate using descriptor contract v1."""
    if state.map.width != MAP_SIZE or state.map.height != MAP_SIZE:
        raise ValueError("candidate descriptor v1 requires a 6x6 map")
    try:
        key = action_key(action)
    except ValueError as exc:
        raise ValueError("cannot describe an invalid action identity") from exc
    values = np.zeros(DESCRIPTOR_SIZE, dtype=np.float32)
    values[key[0] - 1] = 1.0
    if type(action) is EndTurn:
        return values

    unit = state.units.view(action.unit_id)
    unit_type = state.rules.unit(unit.kind)
    values[4] = 1
    values[5 + (int(unit.kind) - 1)] = 1
    values[8:10] = _relative_owner(unit.owner, state.active_owner)
    values[10] = unit.hp / unit.max_hp
    values[11] = unit.movement_remaining / unit_type.movement
    values[12:15] = unit.moved, unit.attacked, unit_type.can_capture_city
    values[15:17] = _coordinate_features(unit.position)

    if type(action) is Move:
        subject_position = action.destination
        values[17] = 1
        values[19] = 1
        quote = movement_quote(state, action.unit_id, action.destination)
        if quote is None:
            raise ValueError("move candidate is not legal in the supplied state")
        values[38] = quote.cost / MAX_MOVE_COST
        values[39] = state.map.edge_has_river(unit.position, action.destination)
        values[40] = quote.full_movement_river_crossing
        values[41] = quote.remaining_after / unit_type.movement
    else:
        if action.target_kind != TargetKind.CITY:
            raise ValueError("candidate descriptor v1 supports city targets only")
        city = state.cities.view(action.target_id)
        subject_position = city.position
        values[18] = 1
        values[21] = 1
        values[24] = city.hp / city.max_hp
        values[25] = 1
        values[26:28] = _relative_owner(city.owner, state.active_owner)

    values[22:24] = _coordinate_features(subject_position)
    terrain = state.map.terrain_at(subject_position)
    terrain_index = {
        Terrain.OCEAN: 28,
        Terrain.PLAINS: 29,
        Terrain.HILLS: 30,
        Terrain.MOUNTAINS: 31,
    }[terrain]
    values[terrain_index] = 1
    values[32] = state.map.feature_at(subject_position) == Feature.WOODS
    values[33:38] = _relationship(unit.position, subject_position)
    if not np.isfinite(values).all() or not ((-1 <= values) & (values <= 1)).all():
        raise ValueError("candidate descriptor is outside the v1 feature bounds")
    return values


@dataclass(frozen=True, slots=True, eq=False)
class CandidateSnapshot:
    """Immutable decision-local action list and its exact audit identity."""

    episode_identity: str
    action_count: int
    actions: tuple[Action, ...]
    action_keys: tuple[ActionKey, ...]
    descriptors: np.ndarray
    key_array: np.ndarray
    state_digest: str
    decision_digest: str
    descriptor_version: int = DESCRIPTOR_VERSION
    key_version: int = ACTION_KEY_VERSION
    order_version: int = CANDIDATE_ORDER_VERSION
    snapshot_version: int = CANDIDATE_SNAPSHOT_VERSION

    def __post_init__(self) -> None:
        count = len(self.actions)
        if (
            not self.episode_identity
            or type(self.action_count) is not int
            or self.action_count < 0
            or len(self.action_keys) != count
            or self.descriptors.shape != (count, DESCRIPTOR_SIZE)
            or self.descriptors.dtype != np.float32
            or self.key_array.shape != (count, ACTION_KEY_SIZE)
            or self.key_array.dtype != np.int32
        ):
            raise ValueError("invalid CandidateSnapshot fields")
        if self.descriptors.flags.writeable or self.key_array.flags.writeable:
            raise ValueError("CandidateSnapshot arrays must be read-only")

    @property
    def candidate_count(self) -> int:
        return len(self.actions)


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def build_candidate_snapshot(
    game: Game, *, episode_identity: str, action_count: int | None = None
) -> CandidateSnapshot:
    """Build one pure, sorted decision from the engine's complete legal set."""
    if type(episode_identity) is not str or not episode_identity:
        raise ValueError("episode identity must be a nonempty string")
    expected_count = len(game.actions)
    action_count = expected_count if action_count is None else action_count
    if type(action_count) is not int or action_count != expected_count:
        raise ValueError("action count must equal the game's accepted-action count")
    before = game.snapshot()
    discovered = game.legal_actions()
    if game.snapshot() != before:
        raise RuntimeError("legal-action discovery mutated game state")
    keyed = tuple((action_key(action), action) for action in discovered)
    keys = tuple(item[0] for item in keyed)
    if len(keys) != len(set(keys)):
        raise ValueError("legal-action discovery returned duplicate typed identities")
    ordered = tuple(sorted(keyed, key=lambda item: item[0]))
    action_keys = tuple(item[0] for item in ordered)
    actions = tuple(item[1] for item in ordered)
    if actions and (
        type(actions[-1]) is not EndTurn
        or any(type(action) is EndTurn for action in actions[:-1])
    ):
        raise ValueError("a live candidate list must contain one final EndTurn")

    descriptors = np.asarray(
        [candidate_descriptor(game.state, action) for action in actions],
        dtype="<f4",
    ).reshape(len(actions), DESCRIPTOR_SIZE)
    key_array = np.asarray(action_keys, dtype="<i4").reshape(
        len(actions), ACTION_KEY_SIZE
    )
    state_payload = {
        "episode_identity": episode_identity,
        "action_count": action_count,
        "snapshot": encode_snapshot(before),
    }
    state_digest = _digest(canonical_json(state_payload).encode())
    header = canonical_json(
        {
            "snapshot_version": CANDIDATE_SNAPSHOT_VERSION,
            "descriptor_version": DESCRIPTOR_VERSION,
            "key_version": ACTION_KEY_VERSION,
            "order_version": CANDIDATE_ORDER_VERSION,
            "state_digest": state_digest,
        }
    ).encode()
    decision_digest = _digest(
        header + b"\0" + key_array.tobytes(order="C") + descriptors.tobytes(order="C")
    )
    descriptors = np.frombuffer(descriptors.tobytes(order="C"), dtype="<f4").reshape(
        len(actions), DESCRIPTOR_SIZE
    )
    key_array = np.frombuffer(key_array.tobytes(order="C"), dtype="<i4").reshape(
        len(actions), ACTION_KEY_SIZE
    )
    return CandidateSnapshot(
        episode_identity,
        action_count,
        actions,
        action_keys,
        descriptors,
        key_array,
        state_digest,
        decision_digest,
    )
