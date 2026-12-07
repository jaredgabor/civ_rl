"""Array-backed city state; a zero-HP city remains until captured."""

from dataclasses import dataclass

import numpy as np

from engine.rules import STANDARD_RULES, Ruleset
from engine.types import Coordinate, Owner
from engine.units import UnitStates


@dataclass(frozen=True, slots=True)
class CityView:
    id: int
    owner: Owner
    position: Coordinate
    hp: int
    max_hp: int
    active: bool


class CityStates:
    """Fixed-capacity cities with stable IDs; occupancy lives in unit state."""

    def __init__(self, max_cities: int = 10, rules: Ruleset = STANDARD_RULES) -> None:
        if type(max_cities) is not int or max_cities <= 0:
            raise ValueError("max_cities must be a positive integer")
        self.rules = rules
        self.capacity = max_cities
        self.count = 0
        self.city_location = np.zeros((max_cities, 2), dtype=np.int32)
        self.city_owner = np.zeros(max_cities, dtype=np.int16)
        self.city_hp = np.zeros(max_cities, dtype=np.int32)
        self.city_max_hp = np.zeros(max_cities, dtype=np.int32)
        self.city_active = np.zeros(max_cities, dtype=np.bool_)

    def _check_id(self, city_id: int) -> None:
        if type(city_id) is not int or not 0 <= city_id < self.count:
            raise ValueError(f"unknown city ID: {city_id}")

    def spawn(self, owner: Owner, position: Coordinate) -> int:
        if self.count >= self.capacity:
            raise ValueError("city capacity exceeded")
        if not isinstance(owner, Owner):
            raise ValueError("owner must be an Owner")
        position = UnitStates._position(position)
        city_id = self.count
        self.city_location[city_id] = position
        self.city_owner[city_id] = int(owner)
        self.city_hp[city_id] = self.rules.city_max_hp
        self.city_max_hp[city_id] = self.rules.city_max_hp
        self.city_active[city_id] = True
        self.count += 1
        return city_id

    def view(self, city_id: int) -> CityView:
        self._check_id(city_id)
        return CityView(
            id=city_id,
            owner=Owner(int(self.city_owner[city_id])),
            position=tuple(int(value) for value in self.city_location[city_id]),
            hp=int(self.city_hp[city_id]),
            max_hp=int(self.city_max_hp[city_id]),
            active=bool(self.city_active[city_id]),
        )

    def snapshot(self) -> tuple[CityView, ...]:
        return tuple(self.view(city_id) for city_id in range(self.count))

    def active_ids(self, owner: Owner | None = None) -> tuple[int, ...]:
        return tuple(
            city_id
            for city_id in range(self.count)
            if self.city_active[city_id]
            and (owner is None or self.city_owner[city_id] == owner)
        )

    def damage(self, city_id: int, amount: int) -> int:
        self._check_id(city_id)
        if not self.city_active[city_id]:
            raise ValueError("cannot damage a captured city")
        if type(amount) is not int or amount < 0:
            raise ValueError("damage must be a nonnegative integer")
        before = int(self.city_hp[city_id])
        self.city_hp[city_id] = max(0, before - amount)
        return before - int(self.city_hp[city_id])

    def heal(self, city_id: int, amount: int) -> int:
        self._check_id(city_id)
        if not self.city_active[city_id]:
            raise ValueError("cannot heal a captured city")
        if type(amount) is not int or amount < 0:
            raise ValueError("healing must be a nonnegative integer")
        before = int(self.city_hp[city_id])
        self.city_hp[city_id] = min(int(self.city_max_hp[city_id]), before + amount)
        return int(self.city_hp[city_id]) - before

    def capture(self, city_id: int) -> None:
        self._check_id(city_id)
        if not self.city_active[city_id] or self.city_hp[city_id] != 0:
            raise ValueError("only an active zero-HP city can be captured")
        self.city_active[city_id] = False

    def copy(self) -> "CityStates":
        duplicate = CityStates(self.capacity, self.rules)
        duplicate.count = self.count
        for name in (
            "city_location",
            "city_owner",
            "city_hp",
            "city_max_hp",
            "city_active",
        ):
            getattr(duplicate, name)[:] = getattr(self, name)
        return duplicate
