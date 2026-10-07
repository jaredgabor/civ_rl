"""Shared hex geometry, immutable scene adapter, and Agg static rendering."""

import struct
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from engine.game import Game
from engine.geometry import hex_center, hex_vertices, shared_hex_edge
from engine.map import HexMap
from engine.scenarios import make_initial_siege, river_terrain_mechanics_scenario
from engine.traces import INITIAL_VICTORY_TRACE, play_trace
from engine.types import Feature, Terrain
from render.map_renderer import HexMapRenderer
from render.scene import scene_from_snapshot


def test_engine_and_renderer_share_centers_and_vertices() -> None:
    hex_map = HexMap(6, 6)
    renderer = HexMapRenderer(hex_size=1.4)
    for coord in ((0, 0), (1, 2), (2, 3), (5, 5)):
        assert hex_map.tile_center(coord, 1.4) == renderer.tile_center(*coord)
        assert renderer.tile_vertices(*coord) == hex_vertices(coord, 1.4)
    assert hex_center(1, 2, 1.4)[0] == pytest.approx(1.4 * np.sqrt(3) * 2.5)


def test_shared_river_edge_is_exactly_on_both_hexes() -> None:
    hex_map = HexMap(4, 4)
    for row in range(4):
        for col in range(4):
            a = (row, col)
            for b in hex_map.get_neighbors(*a):
                edge = shared_hex_edge(a, b)
                assert edge == shared_hex_edge(b, a)
                assert all(
                    any(np.allclose(point, vertex) for vertex in hex_vertices(a))
                    for point in edge
                )
                assert all(
                    any(np.allclose(point, vertex) for vertex in hex_vertices(b))
                    for point in edge
                )
    with pytest.raises(ValueError, match="neighbors"):
        shared_hex_edge((0, 0), (3, 3))


def test_scene_adapter_is_frozen_and_isolated_from_live_state() -> None:
    game = make_initial_siege()
    snapshot = game.snapshot()
    scene = scene_from_snapshot(snapshot)
    assert (scene.width, scene.height, len(scene.tiles)) == (6, 6, 36)
    assert scene.tiles[0].terrain == Terrain.PLAINS
    assert scene.tiles[0].feature == Feature.NONE
    assert len(scene.units) == 3
    assert len(scene.cities) == 1
    with pytest.raises(FrozenInstanceError):
        scene.turn = 4  # type: ignore[misc]
    game.state.units.damage(0, 20)
    assert scene.units[0].hp == 100
    assert snapshot.units[0].hp == 100


def test_renderer_draws_opening_and_capture_without_mutating_snapshots() -> None:
    renderer = HexMapRenderer()
    opening = make_initial_siege().snapshot()
    opening_scene = scene_from_snapshot(opening)
    fig, ax = renderer.render(opening_scene, show_tile_coords=True)
    assert isinstance(fig.canvas, FigureCanvasAgg)
    assert len(ax.patches) >= 36 + 1 + 3
    labels = [text.get_text() for text in ax.texts]
    assert "3,3" in labels
    assert "C0 100/100" in labels
    assert "U0 100/100 MP2" in labels
    assert "W" in labels and "S" in labels
    assert opening == make_initial_siege().snapshot()
    captured = play_trace(INITIAL_VICTORY_TRACE).snapshot()
    captured_scene = scene_from_snapshot(captured)
    fig2, ax2 = renderer.render(captured_scene)
    assert any("captured" in text.get_text() for text in ax2.texts)
    assert any(text.get_text() == "U1 36/100 MP0" for text in ax2.texts)
    assert captured_scene.cities[0].active is False
    fig.clear()
    fig2.clear()


def test_river_line_uses_shared_geometric_edge() -> None:
    game = Game(river_terrain_mechanics_scenario())
    scene = scene_from_snapshot(game.snapshot())
    renderer = HexMapRenderer()
    fig, ax = renderer.render(scene)
    assert len(ax.lines) == 1
    line = ax.lines[0]
    assert np.allclose(line.get_xydata(), shared_hex_edge(*scene.rivers[0]))
    fig.clear()


def test_headless_png_has_fixed_dimensions_and_no_state_mutation(tmp_path) -> None:
    game = make_initial_siege(seed=9)
    snapshot = game.snapshot()
    renderer = HexMapRenderer(figsize=(8.0, 6.0), dpi=100)
    fig, _ = renderer.render(scene_from_snapshot(snapshot))
    path = tmp_path / "opening.png"
    fig.savefig(path, dpi=100)
    payload = path.read_bytes()
    assert payload[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", payload[16:24]) == (800, 600)
    assert game.snapshot() == snapshot
    fig.clear()
