"""Pure variable-entity observations and generalized candidate identities."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Mapping

import numpy as np

from engine.actions import Action, EndTurn, MeleeAttack, Move, RangedAttack
from engine.game import Game
from engine.map import offset_to_cube
from engine.matches import MatchSpec, ObjectiveKind, opponent
from engine.movement import movement_quote
from engine.state import GameState
from engine.types import Feature, Owner, TargetKind, Terrain
from replay.codec import canonical_json, decode_action, encode_snapshot
from rl.candidates import (
    ABSENT,
    ACTION_KEY_SIZE,
    CANDIDATE_ORDER_VERSION,
    DEFAULT_CANDIDATE_CAPACITY,
    DESCRIPTOR_SIZE,
    END_TURN_CODE,
    MELEE_CODE,
    MOVE_CODE,
    RANGED_CODE,
    SUBJECT_CITY,
    SUBJECT_NONE,
    SUBJECT_TILE,
    SUBJECT_UNIT,
)
from rl.config import ACTION_COUNT_FEATURE_SCALE

ENTITY_OBSERVATION_VERSION = 6
ENTITY_SCHEMA_VERSION = 2
ENTITY_DESCRIPTOR_VERSION = 2
ENTITY_ACTION_KEY_VERSION = 2
ENTITY_CANDIDATE_ACTION_VERSION = 4
ENTITY_SNAPSHOT_VERSION = 3
OBJECTIVE_SCHEMA_VERSION = 1

MAX_BOARD_WIDTH = 12
MAX_BOARD_HEIGHT = 12
MAX_TILES = MAX_BOARD_WIDTH * MAX_BOARD_HEIGHT
MAX_UNITS = 20
MAX_CITIES = 10
MAX_CUBE_COORD = 17
MAX_HEX_DISTANCE = 17
MAX_TURN_LIMIT = 100
MAX_BASE_MOVEMENT = 4
MAX_STRENGTH = 100
MAX_HP = 100

TILE_FEATURE_SIZE = 17
UNIT_FEATURE_SIZE = 20
CITY_FEATURE_SIZE = 14
GLOBAL_FEATURE_SIZE = 20
MATCH_UNIT_FEATURE_SIZE = UNIT_FEATURE_SIZE + 1
MATCH_CITY_FEATURE_SIZE = CITY_FEATURE_SIZE + 1
MATCH_GLOBAL_FEATURE_SIZE = GLOBAL_FEATURE_SIZE + 6
MATCH_ENTITY_SCHEMA_VERSION = 3
MATCH_ENTITY_SNAPSHOT_VERSION = 4
TOKEN_CAPACITY = 1 + MAX_TILES + MAX_UNITS + MAX_CITIES

GLOBAL_TOKEN_INDEX = 0
TILE_TOKEN_OFFSET = 1
UNIT_TOKEN_OFFSET = TILE_TOKEN_OFFSET + MAX_TILES
CITY_TOKEN_OFFSET = UNIT_TOKEN_OFFSET + MAX_UNITS

OWNER_NONE = 0
OWNER_FRIENDLY = 1
OWNER_ENEMY = 2

OBJECTIVE_CAPTURE_CITY = 0
OBJECTIVE_HOLD = 1
OBJECTIVE_ELIMINATE = 2
OBJECTIVE_SURVIVE = 3

CUBE_DIRECTIONS = (
    (1, -1, 0),
    (1, 0, -1),
    (0, 1, -1),
    (-1, 1, 0),
    (-1, 0, 1),
    (0, -1, 1),
)

ActionKey = tuple[int, int, int, int, int, int, int]


def _bounded_int(value: object, maximum: int, label: str) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{label} must be an integer in [0, {maximum}]")
    return value


def entity_action_key(action: Action) -> ActionKey:
    """Encode one typed action for IDs and coordinates supported by entity v1."""
    if type(action) is Move:
        unit_id = _bounded_int(action.unit_id, MAX_UNITS - 1, "unit ID")
        if type(action.destination) is not tuple or len(action.destination) != 2:
            raise ValueError("move destination must be a coordinate")
        row = _bounded_int(action.destination[0], MAX_BOARD_HEIGHT - 1, "row")
        col = _bounded_int(action.destination[1], MAX_BOARD_WIDTH - 1, "column")
        return (MOVE_CODE, unit_id, ABSENT, SUBJECT_TILE, ABSENT, row, col)
    if type(action) in (MeleeAttack, RangedAttack):
        unit_id = _bounded_int(action.unit_id, MAX_UNITS - 1, "unit ID")
        if action.target_kind == TargetKind.UNIT:
            subject, maximum = SUBJECT_UNIT, MAX_UNITS - 1
        elif action.target_kind == TargetKind.CITY:
            subject, maximum = SUBJECT_CITY, MAX_CITIES - 1
        else:
            raise ValueError("attack target kind must be a unit or city")
        target = _bounded_int(action.target_id, maximum, "target ID")
        kind = MELEE_CODE if type(action) is MeleeAttack else RANGED_CODE
        return (kind, unit_id, ABSENT, subject, target, ABSENT, ABSENT)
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


def entity_action_from_key(key: object) -> Action:
    """Decode an exact entity-v1 action key and reject noncanonical fields."""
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
            _bounded_int(actor, MAX_UNITS - 1, "unit ID"),
            (
                _bounded_int(row, MAX_BOARD_HEIGHT - 1, "row"),
                _bounded_int(col, MAX_BOARD_WIDTH - 1, "column"),
            ),
        )
    elif kind in (MELEE_CODE, RANGED_CODE):
        if subject == SUBJECT_UNIT:
            target_kind, maximum = TargetKind.UNIT, MAX_UNITS - 1
        elif subject == SUBJECT_CITY:
            target_kind, maximum = TargetKind.CITY, MAX_CITIES - 1
        else:
            raise ValueError("attack key must target a unit or city")
        action_cls = MeleeAttack if kind == MELEE_CODE else RangedAttack
        action = action_cls(
            _bounded_int(actor, MAX_UNITS - 1, "unit ID"),
            target_kind,
            _bounded_int(target, maximum, "target ID"),
        )
    elif kind == END_TURN_CODE:
        try:
            action = EndTurn(Owner(owner))
        except (TypeError, ValueError) as exc:
            raise ValueError("EndTurn key has an invalid owner") from exc
    else:
        raise ValueError(f"unknown action-key kind: {kind!r}")
    if entity_action_key(action) != values:
        raise ValueError("action key contains noncanonical fields")
    return action


def _relative_owner_code(owner: Owner, active: Owner) -> int:
    return OWNER_FRIENDLY if owner == active else OWNER_ENEMY


def _relative_owner_features(owner: Owner, active: Owner) -> tuple[float, float]:
    return float(owner == active), float(owner != active)


def _coordinate_features(position: tuple[int, int]) -> tuple[float, ...]:
    cube = offset_to_cube(*position)
    return (
        position[0] / (MAX_BOARD_HEIGHT - 1),
        position[1] / (MAX_BOARD_WIDTH - 1),
        *(value / MAX_CUBE_COORD for value in cube),
    )


def _relationship(
    actor_position: tuple[int, int], subject_position: tuple[int, int]
) -> tuple[float, ...]:
    actor = offset_to_cube(*actor_position)
    subject = offset_to_cube(*subject_position)
    delta = tuple(subject[index] - actor[index] for index in range(3))
    distance = max(abs(value) for value in delta)
    if distance > MAX_HEX_DISTANCE:
        raise ValueError("entity relationship exceeds the supported board geometry")
    return (
        1.0,
        *(value / MAX_HEX_DISTANCE for value in delta),
        distance / MAX_HEX_DISTANCE,
    )


def entity_candidate_descriptor(state: GameState, action: Action) -> np.ndarray:
    """Generalized descriptor v2, retaining the 42 v1 feature meanings."""
    entity_action_key(action)
    values = np.zeros(DESCRIPTOR_SIZE, dtype=np.float32)
    kind = entity_action_key(action)[0]
    values[kind - 1] = 1.0
    if type(action) is EndTurn:
        return values

    unit = state.units.view(action.unit_id)
    unit_type = state.rules.unit(unit.kind)
    values[4] = 1.0
    values[5 + (int(unit.kind) - 1)] = 1.0
    values[8:10] = _relative_owner_features(unit.owner, state.active_owner)
    values[10] = unit.hp / unit.max_hp
    values[11] = unit.movement_remaining / unit_type.movement
    values[12:15] = unit.moved, unit.attacked, unit_type.can_capture_city
    values[15:17] = _coordinate_features(unit.position)[:2]

    if type(action) is Move:
        subject_position = action.destination
        values[17] = values[19] = 1.0
        quote = movement_quote(state, action.unit_id, action.destination)
        if quote is None:
            raise ValueError("move candidate is not legal in the supplied state")
        values[38] = quote.cost / MAX_BASE_MOVEMENT
        values[39] = state.map.edge_has_river(unit.position, action.destination)
        values[40] = quote.full_movement_river_crossing
        values[41] = quote.remaining_after / unit_type.movement
    elif action.target_kind == TargetKind.CITY:
        city = state.cities.view(action.target_id)
        subject_position = city.position
        values[18] = values[21] = 1.0
        values[24] = city.hp / city.max_hp
        values[25] = city.active
        values[26:28] = _relative_owner_features(city.owner, state.active_owner)
    elif action.target_kind == TargetKind.UNIT:
        target = state.units.view(action.target_id)
        subject_position = target.position
        values[18] = values[20] = 1.0
        values[24] = target.hp / target.max_hp
        values[25] = target.alive
        values[26:28] = _relative_owner_features(target.owner, state.active_owner)
    else:  # pragma: no cover - typed-action guard above
        raise ValueError("attack candidate has an unsupported target")

    values[22:24] = _coordinate_features(subject_position)[:2]
    terrain = state.map.terrain_at(subject_position)
    values[
        {
            Terrain.OCEAN: 28,
            Terrain.PLAINS: 29,
            Terrain.HILLS: 30,
            Terrain.MOUNTAINS: 31,
        }[terrain]
    ] = 1.0
    values[32] = state.map.feature_at(subject_position) == Feature.WOODS
    values[33:38] = _relationship(unit.position, subject_position)
    if not np.isfinite(values).all() or not ((-1 <= values) & (values <= 1)).all():
        raise ValueError("candidate descriptor is outside the v2 feature bounds")
    return values


def _readonly(array: np.ndarray) -> np.ndarray:
    result = np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(
        array.shape
    )
    return result


@dataclass(frozen=True, slots=True, eq=False)
class EntityStateSnapshot:
    """Immutable raw entity state, independent of candidate enumeration."""

    tile_features: np.ndarray
    tile_coordinates: np.ndarray
    tile_keys: np.ndarray
    tile_mask: np.ndarray
    unit_features: np.ndarray
    unit_coordinates: np.ndarray
    unit_keys: np.ndarray
    unit_owners: np.ndarray
    unit_mask: np.ndarray
    city_features: np.ndarray
    city_coordinates: np.ndarray
    city_keys: np.ndarray
    city_owners: np.ndarray
    city_mask: np.ndarray
    global_features: np.ndarray
    objective_ref: np.ndarray
    unit_token_by_id: Mapping[int, int]
    city_token_by_id: Mapping[int, int]
    tile_token_by_position: Mapping[tuple[int, int], int]
    digest: str
    opponent_objective_ref: np.ndarray | None = None
    schema_version: int = ENTITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        expected = {
            "tile_features": (MAX_TILES, TILE_FEATURE_SIZE),
            "tile_coordinates": (MAX_TILES, 3),
            "tile_keys": (MAX_TILES, 2),
            "tile_mask": (MAX_TILES,),
            "unit_features": (
                MAX_UNITS,
                MATCH_UNIT_FEATURE_SIZE
                if self.schema_version == MATCH_ENTITY_SCHEMA_VERSION
                else UNIT_FEATURE_SIZE,
            ),
            "unit_coordinates": (MAX_UNITS, 3),
            "unit_keys": (MAX_UNITS,),
            "unit_owners": (MAX_UNITS,),
            "unit_mask": (MAX_UNITS,),
            "city_features": (
                MAX_CITIES,
                MATCH_CITY_FEATURE_SIZE
                if self.schema_version == MATCH_ENTITY_SCHEMA_VERSION
                else CITY_FEATURE_SIZE,
            ),
            "city_coordinates": (MAX_CITIES, 3),
            "city_keys": (MAX_CITIES,),
            "city_owners": (MAX_CITIES,),
            "city_mask": (MAX_CITIES,),
            "global_features": (
                MATCH_GLOBAL_FEATURE_SIZE
                if self.schema_version == MATCH_ENTITY_SCHEMA_VERSION
                else GLOBAL_FEATURE_SIZE,
            ),
            "objective_ref": (1,),
        }
        if self.schema_version == MATCH_ENTITY_SCHEMA_VERSION:
            expected["opponent_objective_ref"] = (1,)
        elif (
            self.schema_version != ENTITY_SCHEMA_VERSION
            or self.opponent_objective_ref is not None
        ):
            raise ValueError("invalid entity schema version")
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in expected and (
                not isinstance(value, np.ndarray)
                or value.shape != expected[field.name]
                or value.flags.writeable
            ):
                raise ValueError(f"invalid immutable entity array: {field.name}")

    def arrays(self) -> dict[str, np.ndarray]:
        result = {
            name: getattr(self, name)
            for name in (
                "tile_features",
                "tile_coordinates",
                "tile_keys",
                "tile_mask",
                "unit_features",
                "unit_coordinates",
                "unit_keys",
                "unit_owners",
                "unit_mask",
                "city_features",
                "city_coordinates",
                "city_keys",
                "city_owners",
                "city_mask",
                "global_features",
                "objective_ref",
            )
        }
        if self.opponent_objective_ref is not None:
            result["opponent_objective_ref"] = self.opponent_objective_ref
        return result


def build_entity_state(
    game: Game, *, action_count: int | None = None, perspective: Owner | None = None
) -> EntityStateSnapshot:
    """Build a pure canonical entity representation from public engine state."""
    action_count = len(game.actions) if action_count is None else action_count
    if type(action_count) is not int or action_count != len(game.actions):
        raise ValueError("action count must equal the game's accepted-action count")
    state, scenario = game.state, game.scenario
    match = scenario if isinstance(scenario, MatchSpec) else None
    if match is not None:
        if perspective is None:
            perspective = state.active_owner
        if perspective != state.active_owner and state.match_result is None:
            raise ValueError("match actor perspective must own the active phase")
    elif perspective is not None:
        raise ValueError("legacy entity observation has a fixed perspective")
    viewer = state.active_owner if perspective is None else perspective
    if not (
        1 <= state.map.width <= MAX_BOARD_WIDTH
        and 1 <= state.map.height <= MAX_BOARD_HEIGHT
    ):
        raise ValueError("entity observation supports boards through 12x12")
    if state.units.count > MAX_UNITS or state.cities.count > MAX_CITIES:
        raise ValueError("entity observation capacity exceeded")
    if state.turn_limit > MAX_TURN_LIMIT:
        raise ValueError("entity observation turn limit exceeds the contract")
    defender_cities = [
        city_id
        for city_id in range(state.cities.count)
        if state.cities.view(city_id).owner == Owner.DEFENDER
    ]
    if match is None and (len(scenario.cities) != 1 or len(defender_cities) != 1):
        raise ValueError("objective schema v1 requires one defender city")
    objective_city_id = (
        defender_cities[0] if match is None else match.objective(viewer).target_city_id
    )
    opponent_city_id = (
        None if match is None else match.objective(opponent(viewer)).target_city_id
    )

    tile_features = np.zeros((MAX_TILES, TILE_FEATURE_SIZE), dtype="<f4")
    tile_coordinates = np.full((MAX_TILES, 3), -1, dtype="<i2")
    tile_keys = np.full((MAX_TILES, 2), -1, dtype="<i2")
    tile_mask = np.zeros(MAX_TILES, dtype=np.int8)
    tile_tokens: dict[tuple[int, int], int] = {}
    for slot, position in enumerate(
        (row, col) for row in range(state.map.height) for col in range(state.map.width)
    ):
        cube = offset_to_cube(*position)
        terrain = state.map.terrain_at(position)
        tile_features[slot, int(terrain) - 1] = 1.0
        tile_features[slot, 4] = state.map.feature_at(position) == Feature.WOODS
        tile_features[slot, 5] = state.map.is_passable(position)
        tile_features[slot, 6:11] = _coordinate_features(position)
        for neighbor in state.map.get_neighbors(*position):
            target = offset_to_cube(*neighbor)
            delta = tuple(target[i] - cube[i] for i in range(3))
            tile_features[slot, 11 + CUBE_DIRECTIONS.index(delta)] = (
                state.map.edge_has_river(position, neighbor)
            )
        tile_coordinates[slot] = cube
        tile_keys[slot] = position
        tile_mask[slot] = 1
        tile_tokens[position] = TILE_TOKEN_OFFSET + slot

    unit_features = np.zeros(
        (MAX_UNITS, MATCH_UNIT_FEATURE_SIZE if match else UNIT_FEATURE_SIZE),
        dtype="<f4",
    )
    unit_coordinates = np.full((MAX_UNITS, 3), -1, dtype="<i2")
    unit_keys = np.full(MAX_UNITS, -1, dtype="<i2")
    unit_owners = np.zeros(MAX_UNITS, dtype=np.int8)
    unit_mask = np.zeros(MAX_UNITS, dtype=np.int8)
    unit_tokens: dict[int, int] = {}
    for slot, unit_id in enumerate(state.units.live_ids()):
        unit = state.units.view(unit_id)
        rule = state.rules.unit(unit.kind)
        cube = offset_to_cube(*unit.position)
        row = unit_features[slot]
        row[int(unit.kind) - 1] = 1.0
        row[3:5] = _relative_owner_features(unit.owner, viewer)
        row[5] = unit.hp / unit.max_hp
        row[6] = unit.max_hp / MAX_HP
        row[7] = unit.movement_remaining / rule.movement
        row[8] = rule.movement / MAX_BASE_MOVEMENT
        row[9:12] = unit.moved, unit.attacked, rule.can_capture_city
        row[12] = rule.melee_strength / MAX_STRENGTH
        row[13] = rule.ranged_strength / MAX_STRENGTH
        row[14] = rule.attack_range / 2
        row[15:20] = _coordinate_features(unit.position)
        if match is not None:
            row[20] = unit.fortified
        unit_coordinates[slot] = cube
        unit_keys[slot] = unit.id
        unit_owners[slot] = _relative_owner_code(unit.owner, viewer)
        unit_mask[slot] = 1
        unit_tokens[unit.id] = UNIT_TOKEN_OFFSET + slot

    city_features = np.zeros(
        (MAX_CITIES, MATCH_CITY_FEATURE_SIZE if match else CITY_FEATURE_SIZE),
        dtype="<f4",
    )
    city_coordinates = np.full((MAX_CITIES, 3), -1, dtype="<i2")
    city_keys = np.full(MAX_CITIES, -1, dtype="<i2")
    city_owners = np.zeros(MAX_CITIES, dtype=np.int8)
    city_mask = np.zeros(MAX_CITIES, dtype=np.int8)
    city_tokens: dict[int, int] = {}
    for slot, city in enumerate(state.cities.snapshot()):
        cube = offset_to_cube(*city.position)
        row = city_features[slot]
        row[0:2] = _relative_owner_features(city.owner, viewer)
        row[2] = city.hp / city.max_hp
        row[3] = city.max_hp / MAX_HP
        row[4] = city.active
        row[5] = state.rules.city_strength / MAX_STRENGTH
        row[6:11] = _coordinate_features(city.position)
        row[11] = city.id == objective_city_id
        garrison_id = state.unit_at(city.position)
        garrisoned = (
            garrison_id is not None
            and state.units.view(garrison_id).owner == city.owner
        )
        row[12] = garrisoned
        row[13] = state.city_defense_strength(city.id) / MAX_STRENGTH
        if match is not None:
            row[14] = city.id == opponent_city_id
        city_coordinates[slot] = cube
        city_keys[slot] = city.id
        city_owners[slot] = _relative_owner_code(city.owner, viewer)
        city_mask[slot] = 1
        city_tokens[city.id] = CITY_TOKEN_OFFSET + slot

    initial_attackers = sum(unit.owner == Owner.ATTACKER for unit in scenario.units)
    initial_defenders = sum(unit.owner == Owner.DEFENDER for unit in scenario.units)
    global_features = np.zeros(
        MATCH_GLOBAL_FEATURE_SIZE if match else GLOBAL_FEATURE_SIZE, dtype="<f4"
    )
    global_features[0] = (
        state.active_owner == viewer if match else state.active_owner == Owner.ATTACKER
    )
    global_features[1] = (
        state.active_owner != viewer if match else state.active_owner == Owner.DEFENDER
    )
    global_features[2] = (
        state.active_owner == viewer if match else state.active_owner == Owner.ATTACKER
    )
    global_features[3] = state.turn / state.turn_limit
    global_features[4] = state.turn_limit / MAX_TURN_LIMIT
    global_features[5] = min(action_count / ACTION_COUNT_FEATURE_SCALE, 1.0)
    global_features[6] = state.map.width / MAX_BOARD_WIDTH
    global_features[7] = state.map.height / MAX_BOARD_HEIGHT
    objective_indices = {
        ObjectiveKind.CAPTURE_CITY: OBJECTIVE_CAPTURE_CITY,
        ObjectiveKind.DEFEND_CITY: OBJECTIVE_HOLD,
        ObjectiveKind.ELIMINATE: OBJECTIVE_ELIMINATE,
        ObjectiveKind.SURVIVE: OBJECTIVE_SURVIVE,
    }
    if match is None:
        global_features[8 + OBJECTIVE_CAPTURE_CITY] = 1.0
    else:
        global_features[8 + objective_indices[match.objective(viewer).kind]] = 1.0
        global_features[
            20 + objective_indices[match.objective(opponent(viewer)).kind]
        ] = 1.0
        global_features[24] = match.initiative == viewer
        global_features[25] = (state.turn_limit - state.turn + 1) / state.turn_limit
    own = viewer if match else Owner.ATTACKER
    enemy = opponent(own)
    global_features[12] = len(state.units.live_ids(own)) / MAX_UNITS
    global_features[13] = len(state.units.live_ids(enemy)) / MAX_UNITS
    global_features[14] = (
        initial_attackers if own == Owner.ATTACKER else initial_defenders
    ) / MAX_UNITS
    global_features[15] = (
        initial_defenders if own == Owner.ATTACKER else initial_attackers
    ) / MAX_UNITS
    global_features[16] = len(state.cities.active_ids(own)) / MAX_CITIES
    global_features[17] = len(state.cities.active_ids(enemy)) / MAX_CITIES
    global_features[18] = state.cities.count / MAX_CITIES
    global_features[19] = state.outcome is not None
    objective_ref = np.asarray(
        [-1 if objective_city_id is None else city_tokens[objective_city_id]],
        dtype="<i2",
    )

    arrays = {
        "tile_features": tile_features,
        "tile_coordinates": tile_coordinates,
        "tile_keys": tile_keys,
        "tile_mask": tile_mask,
        "unit_features": unit_features,
        "unit_coordinates": unit_coordinates,
        "unit_keys": unit_keys,
        "unit_owners": unit_owners,
        "unit_mask": unit_mask,
        "city_features": city_features,
        "city_coordinates": city_coordinates,
        "city_keys": city_keys,
        "city_owners": city_owners,
        "city_mask": city_mask,
        "global_features": global_features,
        "objective_ref": objective_ref,
    }
    if match is not None:
        arrays["opponent_objective_ref"] = np.asarray(
            [-1 if opponent_city_id is None else city_tokens[opponent_city_id]],
            dtype="<i2",
        )
    for name, array in arrays.items():
        if not np.isfinite(array).all():
            raise ValueError(f"entity array is nonfinite: {name}")
        if name.endswith("features") and not ((-1 <= array) & (array <= 1)).all():
            raise ValueError(f"entity features are outside the contract: {name}")
    digest_header = {
        "schema": MATCH_ENTITY_SCHEMA_VERSION if match else ENTITY_SCHEMA_VERSION,
        "action_count": action_count,
        "snapshot": encode_snapshot(game.snapshot()),
    }
    if match is not None:
        digest_header.update(
            perspective=int(viewer),
            match_objectives=[obj.kind.value for obj in match.objectives],
            match_targets=[obj.target_city_id for obj in match.objectives],
            match_initiative=int(match.initiative),
        )
    digest_input = canonical_json(digest_header).encode()
    for name in sorted(arrays):
        digest_input += b"\0" + name.encode() + b"\0" + arrays[name].tobytes()
    digest = hashlib.sha256(digest_input).hexdigest()
    readonly = {name: _readonly(array) for name, array in arrays.items()}
    return EntityStateSnapshot(
        **readonly,
        unit_token_by_id=MappingProxyType(unit_tokens),
        city_token_by_id=MappingProxyType(city_tokens),
        tile_token_by_position=MappingProxyType(tile_tokens),
        digest=digest,
        schema_version=MATCH_ENTITY_SCHEMA_VERSION if match else ENTITY_SCHEMA_VERSION,
    )


@dataclass(frozen=True, slots=True, eq=False)
class EntityCandidateSnapshot:
    """One immutable entity observation plus its exact legal candidate list."""

    episode_identity: str
    action_count: int
    actions: tuple[Action, ...]
    action_keys: tuple[ActionKey, ...]
    descriptors: np.ndarray
    key_array: np.ndarray
    references: np.ndarray
    entities: EntityStateSnapshot
    state_digest: str
    decision_digest: str
    descriptor_version: int = ENTITY_DESCRIPTOR_VERSION
    key_version: int = ENTITY_ACTION_KEY_VERSION
    order_version: int = CANDIDATE_ORDER_VERSION
    snapshot_version: int = ENTITY_SNAPSHOT_VERSION

    def __post_init__(self) -> None:
        count = len(self.actions)
        if (
            not self.episode_identity
            or self.action_count < 0
            or len(self.action_keys) != count
            or self.descriptors.shape != (count, DESCRIPTOR_SIZE)
            or self.key_array.shape != (count, ACTION_KEY_SIZE)
            or self.references.shape != (count, 2)
            or any(
                array.flags.writeable
                for array in (self.descriptors, self.key_array, self.references)
            )
        ):
            raise ValueError("invalid immutable entity candidate snapshot")

    @property
    def candidate_count(self) -> int:
        return len(self.actions)


def _candidate_references(
    entities: EntityStateSnapshot, action: Action
) -> tuple[int, int]:
    if type(action) is EndTurn:
        return ABSENT, ABSENT
    try:
        actor = entities.unit_token_by_id[action.unit_id]
    except KeyError as exc:
        raise ValueError("candidate actor is absent from entity tokens") from exc
    if type(action) is Move:
        subject = entities.tile_token_by_position[action.destination]
    elif action.target_kind == TargetKind.CITY:
        subject = entities.city_token_by_id[action.target_id]
    elif action.target_kind == TargetKind.UNIT:
        subject = entities.unit_token_by_id[action.target_id]
    else:  # pragma: no cover - typed-action guard
        raise ValueError("candidate target is absent from entity tokens")
    return actor, subject


def build_entity_candidate_snapshot(
    game: Game,
    *,
    episode_identity: str,
    action_count: int | None = None,
    perspective: Owner | None = None,
) -> EntityCandidateSnapshot:
    """Build a pure, canonical entity state and sorted complete legal list."""
    if type(episode_identity) is not str or not episode_identity:
        raise ValueError("episode identity must be a nonempty string")
    expected = len(game.actions)
    action_count = expected if action_count is None else action_count
    if type(action_count) is not int or action_count != expected:
        raise ValueError("action count must equal the game's accepted-action count")
    before = game.snapshot()
    entities = build_entity_state(
        game, action_count=action_count, perspective=perspective
    )
    discovered = game.legal_actions()
    if game.snapshot() != before:
        raise RuntimeError("entity decision construction mutated game state")
    keyed = tuple((entity_action_key(action), action) for action in discovered)
    if len(keyed) != len({key for key, _ in keyed}):
        raise ValueError("legal actions contain duplicate generalized identities")
    ordered = tuple(sorted(keyed, key=lambda item: item[0]))
    action_keys = tuple(item[0] for item in ordered)
    actions = tuple(item[1] for item in ordered)
    if actions and (
        type(actions[-1]) is not EndTurn
        or any(type(action) is EndTurn for action in actions[:-1])
    ):
        raise ValueError("a live candidate list must contain one final EndTurn")
    if len(actions) > DEFAULT_CANDIDATE_CAPACITY:
        raise ValueError("legal candidate count exceeds the entity contract")
    descriptors = np.asarray(
        [entity_candidate_descriptor(game.state, action) for action in actions],
        dtype="<f4",
    ).reshape(len(actions), DESCRIPTOR_SIZE)
    keys = np.asarray(action_keys, dtype="<i4").reshape(len(actions), ACTION_KEY_SIZE)
    references = np.asarray(
        [_candidate_references(entities, action) for action in actions], dtype="<i2"
    ).reshape(len(actions), 2)
    header = canonical_json(
        {
            "snapshot_version": MATCH_ENTITY_SNAPSHOT_VERSION
            if game.state.match_spec
            else ENTITY_SNAPSHOT_VERSION,
            "schema_version": entities.schema_version,
            "descriptor_version": ENTITY_DESCRIPTOR_VERSION,
            "key_version": ENTITY_ACTION_KEY_VERSION,
            "order_version": CANDIDATE_ORDER_VERSION,
            "state_digest": entities.digest,
        }
    ).encode()
    decision_digest = hashlib.sha256(
        header + b"\0" + keys.tobytes() + descriptors.tobytes() + references.tobytes()
    ).hexdigest()
    return EntityCandidateSnapshot(
        episode_identity,
        action_count,
        actions,
        action_keys,
        _readonly(descriptors),
        _readonly(keys),
        _readonly(references),
        entities,
        entities.digest,
        decision_digest,
        snapshot_version=MATCH_ENTITY_SNAPSHOT_VERSION
        if game.state.match_spec
        else ENTITY_SNAPSHOT_VERSION,
    )


def audit_entity_candidate_steps(record, steps: object) -> None:
    """Rebuild attacker decisions and hidden defender phases from replay truth."""
    if not isinstance(steps, list):
        raise ValueError("entity sidecar steps must be a list")
    game = Game(record.scenario, seed=record.seed)
    action_offset = 0
    for index, saved in enumerate(steps):
        if action_offset >= len(record.actions):
            raise ValueError("entity sidecar contains more attacker steps than replay")
        action = record.actions[action_offset]
        decision = build_entity_candidate_snapshot(
            game,
            episode_identity=saved["candidate_episode_identity"],
            action_count=action_offset,
        )
        selected = saved["candidate_index"]
        if (
            decision.decision_digest != saved["candidate_list_digest"]
            or decision.candidate_count != saved["candidate_count"]
            or list(decision.action_keys[selected]) != saved["typed_action_key"]
            or decision.actions[selected] != action
        ):
            raise ValueError(f"entity candidate mapping differs at step {index}")
        game.apply(action)
        action_offset += 1
        for encoded in saved.get("defender_phase_actions", []):
            defender_action = decode_action(encoded)
            if (
                action_offset >= len(record.actions)
                or record.actions[action_offset] != defender_action
            ):
                raise ValueError(f"defender phase differs at step {index}")
            game.apply(defender_action)
            action_offset += 1
    if action_offset != len(record.actions):
        raise ValueError("entity sidecar step count differs from replay")
    if game.snapshot() != record.final_snapshot:
        raise ValueError("entity sidecar replay ended in a different state")
