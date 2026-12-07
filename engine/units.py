"""Array-backed mutable unit state and immutable inspection records."""

from dataclasses import dataclass

import numpy as np

from engine.rules import STANDARD_RULES, Ruleset
from engine.types import Coordinate, Owner, UnitKind


@dataclass(frozen=True, slots=True)
class UnitView:
    id: int
    owner: Owner
    kind: UnitKind
    position: Coordinate
    hp: int
    max_hp: int
    movement_remaining: int
    moved: bool
    attacked: bool
    alive: bool
    fortified: bool = False


class UnitStates:
    """Fixed-capacity unit arrays. IDs are allocated monotonically per episode."""

    def __init__(self, max_units: int = 20, rules: Ruleset = STANDARD_RULES) -> None:
        if type(max_units) is not int or max_units <= 0:
            raise ValueError("max_units must be a positive integer")
        self.rules = rules
        self.capacity = max_units
        self.count = 0
        self.unit_type = np.zeros(max_units, dtype=np.int16)
        self.unit_owner = np.zeros(max_units, dtype=np.int16)
        self.unit_hp = np.zeros(max_units, dtype=np.int32)
        self.unit_max_hp = np.zeros(max_units, dtype=np.int32)
        self.unit_movement_remaining = np.zeros(max_units, dtype=np.int32)
        self.unit_position = np.zeros((max_units, 2), dtype=np.int32)
        self.unit_alive = np.zeros(max_units, dtype=np.bool_)
        self.unit_moved = np.zeros(max_units, dtype=np.bool_)
        self.unit_attacked = np.zeros(max_units, dtype=np.bool_)
        self.unit_fortified = np.zeros(max_units, dtype=np.bool_)

    def _check_id(self, unit_id: int) -> None:
        if type(unit_id) is not int or not 0 <= unit_id < self.count:
            raise ValueError(f"unknown unit ID: {unit_id}")

    @staticmethod
    def _position(position: Coordinate) -> Coordinate:
        if (
            not isinstance(position, tuple)
            or len(position) != 2
            or any(type(value) is not int or value < 0 for value in position)
        ):
            raise ValueError("position must be a nonnegative (row, col) pair")
        return position

    def spawn(self, owner: Owner, kind: UnitKind, position: Coordinate) -> int:
        if self.count >= self.capacity:
            raise ValueError("unit capacity exceeded")
        if not isinstance(owner, Owner):
            raise ValueError("owner must be an Owner")
        if not isinstance(kind, UnitKind):
            raise ValueError("kind must be a UnitKind")
        position = self._position(position)
        unit_type = self.rules.unit(kind)
        unit_id = self.count
        self.unit_type[unit_id] = int(kind)
        self.unit_owner[unit_id] = int(owner)
        self.unit_hp[unit_id] = unit_type.max_hp
        self.unit_max_hp[unit_id] = unit_type.max_hp
        self.unit_movement_remaining[unit_id] = unit_type.movement
        self.unit_position[unit_id] = position
        self.unit_alive[unit_id] = True
        self.count += 1
        return unit_id

    def view(self, unit_id: int) -> UnitView:
        self._check_id(unit_id)
        return UnitView(
            id=unit_id,
            owner=Owner(int(self.unit_owner[unit_id])),
            kind=UnitKind(int(self.unit_type[unit_id])),
            position=tuple(int(value) for value in self.unit_position[unit_id]),
            hp=int(self.unit_hp[unit_id]),
            max_hp=int(self.unit_max_hp[unit_id]),
            movement_remaining=int(self.unit_movement_remaining[unit_id]),
            moved=bool(self.unit_moved[unit_id]),
            attacked=bool(self.unit_attacked[unit_id]),
            alive=bool(self.unit_alive[unit_id]),
            fortified=bool(self.unit_fortified[unit_id]),
        )

    def snapshot(self) -> tuple[UnitView, ...]:
        return tuple(self.view(unit_id) for unit_id in range(self.count))

    def live_ids(self, owner: Owner | None = None) -> tuple[int, ...]:
        return tuple(
            unit_id
            for unit_id in range(self.count)
            if self.unit_alive[unit_id]
            and (owner is None or self.unit_owner[unit_id] == owner)
        )

    def kill(self, unit_id: int) -> None:
        self._check_id(unit_id)
        if not self.unit_alive[unit_id]:
            raise ValueError("unit is already dead")
        self.unit_hp[unit_id] = 0
        self.unit_movement_remaining[unit_id] = 0
        self.unit_alive[unit_id] = False
        self.unit_fortified[unit_id] = False

    def damage(self, unit_id: int, amount: int) -> int:
        self._check_id(unit_id)
        if not self.unit_alive[unit_id]:
            raise ValueError("cannot damage a dead unit")
        if type(amount) is not int or amount < 0:
            raise ValueError("damage must be a nonnegative integer")
        before = int(self.unit_hp[unit_id])
        self.unit_hp[unit_id] = max(0, before - amount)
        if self.unit_hp[unit_id] == 0:
            self.kill(unit_id)
        return before - int(self.unit_hp[unit_id])

    def heal(self, unit_id: int, amount: int) -> int:
        self._check_id(unit_id)
        if not self.unit_alive[unit_id]:
            raise ValueError("cannot heal a dead unit")
        if type(amount) is not int or amount < 0:
            raise ValueError("healing must be a nonnegative integer")
        before = int(self.unit_hp[unit_id])
        self.unit_hp[unit_id] = min(int(self.unit_max_hp[unit_id]), before + amount)
        return int(self.unit_hp[unit_id]) - before

    def begin_turn(self, owner: Owner) -> None:
        if not isinstance(owner, Owner):
            raise ValueError("owner must be an Owner")
        for unit_id in self.live_ids(owner):
            kind = UnitKind(int(self.unit_type[unit_id]))
            self.unit_movement_remaining[unit_id] = self.rules.unit(kind).movement
            self.unit_moved[unit_id] = False
            self.unit_attacked[unit_id] = False

    def copy(self) -> "UnitStates":
        duplicate = UnitStates(self.capacity, self.rules)
        duplicate.count = self.count
        for name in (
            "unit_type",
            "unit_owner",
            "unit_hp",
            "unit_max_hp",
            "unit_movement_remaining",
            "unit_position",
            "unit_alive",
            "unit_moved",
            "unit_attacked",
            "unit_fortified",
        ):
            getattr(duplicate, name)[:] = getattr(self, name)
        return duplicate
