"""Immutable scene adapter built exclusively from a GameState snapshot."""

from dataclasses import dataclass

from engine.cities import CityView
from engine.state import StateSnapshot
from engine.types import Coordinate, Feature, Outcome, Owner, Terrain
from engine.units import UnitView


@dataclass(frozen=True, slots=True)
class TileScene:
    position: Coordinate
    terrain: Terrain
    feature: Feature


@dataclass(frozen=True, slots=True)
class Scene:
    width: int
    height: int
    tiles: tuple[TileScene, ...]
    rivers: tuple[tuple[Coordinate, Coordinate], ...]
    units: tuple[UnitView, ...]
    cities: tuple[CityView, ...]
    turn: int
    turn_limit: int
    active_owner: Owner
    outcome: Outcome | None
    last_event_repr: str | None


def scene_from_snapshot(snapshot: StateSnapshot) -> Scene:
    """Adapt immutable game truth; never read live arrays or change the snapshot."""
    height = len(snapshot.terrain)
    width = len(snapshot.terrain[0]) if height else 0
    if width == 0 or any(len(row) != width for row in snapshot.terrain):
        raise ValueError("snapshot terrain must be a nonempty rectangle")
    if len(snapshot.features) != height or any(
        len(row) != width for row in snapshot.features
    ):
        raise ValueError("snapshot feature shape does not match terrain")
    tiles = tuple(
        TileScene(
            (row, col),
            Terrain(snapshot.terrain[row][col]),
            Feature(snapshot.features[row][col]),
        )
        for row in range(height)
        for col in range(width)
    )
    return Scene(
        width=width,
        height=height,
        tiles=tiles,
        rivers=snapshot.rivers,
        units=snapshot.units,
        cities=snapshot.cities,
        turn=snapshot.turn,
        turn_limit=snapshot.turn_limit,
        active_owner=snapshot.active_owner,
        outcome=snapshot.outcome,
        last_event_repr=snapshot.last_event_repr,
    )
