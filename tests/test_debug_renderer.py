"""HUD, event overlays, RGB output, save semantics, and figure reuse."""

import struct

import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

from engine.geometry import hex_center
from engine.scenarios import make_initial_siege
from engine.traces import INITIAL_VICTORY_TRACE, MELEE_ONLY_DEFEAT_TRACE
from render.debug_renderer import DebugRenderer


def after_action(trace, action_index: int):
    from engine.game import Game

    game = Game(trace.scenario)
    events = ()
    for action in trace.actions[: action_index + 1]:
        events = game.apply(action)
    return game, trace.actions[action_index], events


def hud_texts(fig) -> list[str]:
    hud = next(ax for ax in fig.axes if ax.get_label() == "civ-rl-hud")
    return [text.get_text() for text in hud.texts]


def test_opening_hud_has_status_city_and_selected_unit_without_wall_capability() -> (
    None
):
    game = make_initial_siege()
    before = game.snapshot()
    renderer = DebugRenderer()
    fig, ax = renderer.render_snapshot(before)
    text = "\n".join(hud_texts(fig))
    assert "Turn 1 / 20" in text
    assert "Active: Attacker" in text
    assert "Status: Ongoing" in text
    assert "City C0: 100/100 HP" in text
    assert "U0 Warrior / Attacker" in text
    assert "UNIT DETAIL (DISPLAY ONLY)" in text
    assert "LAST ACTION\nNone" in text
    assert "EVENTS\nNone" in text
    assert "wall" not in text.lower()
    assert "shot" not in text.lower()
    assert any(patch.get_gid() == "selected-unit-0" for patch in ax.patches)
    assert game.snapshot() == before
    fig.clear()


def test_move_damage_and_healing_overlays_match_event_locations() -> None:
    renderer = DebugRenderer()
    moved, move_action, move_events = after_action(INITIAL_VICTORY_TRACE, 0)
    fig, ax = renderer.render_snapshot(
        moved.snapshot(), last_action=move_action, events=move_events
    )
    arrow = next(
        patch for patch in ax.patches if patch.get_gid() == "event-move-unit-0"
    )
    assert isinstance(arrow, FancyArrowPatch)
    assert "Move unit 0 to (3,2)" in "\n".join(hud_texts(fig))
    fig.clear()

    attacked, attack_action, damage_events = after_action(INITIAL_VICTORY_TRACE, 1)
    fig, ax = renderer.render_snapshot(
        attacked.snapshot(), last_action=attack_action, events=damage_events
    )
    city_ring = next(
        patch for patch in ax.patches if patch.get_gid() == "event-damage-city-0"
    )
    assert isinstance(city_ring, Circle)
    assert city_ring.center == hex_center(3, 3)
    assert "took 25 damage" in "\n".join(hud_texts(fig))
    fig.clear()

    healed, heal_action, heal_events = after_action(INITIAL_VICTORY_TRACE, 8)
    fig, ax = renderer.render_snapshot(
        healed.snapshot(), last_action=heal_action, events=heal_events
    )
    assert any(patch.get_gid() == "event-heal-unit-0" for patch in ax.patches)
    assert any(patch.get_gid() == "event-heal-city-0" for patch in ax.patches)
    assert "healed" in "\n".join(hud_texts(fig))
    fig.clear()


def test_death_capture_and_terminal_frames_are_distinct() -> None:
    renderer = DebugRenderer()
    defeated, last_action, death_events = after_action(
        MELEE_ONLY_DEFEAT_TRACE, len(MELEE_ONLY_DEFEAT_TRACE.actions) - 1
    )
    fig, ax = renderer.render_snapshot(
        defeated.snapshot(), last_action=last_action, events=death_events
    )
    assert any(text.get_gid() == "event-death-unit-0" for text in ax.texts)
    assert "Status: Attackers Destroyed" in "\n".join(hud_texts(fig))
    assert "died" in "\n".join(hud_texts(fig))
    fig.clear()

    captured, last_action, capture_events = after_action(
        INITIAL_VICTORY_TRACE, len(INITIAL_VICTORY_TRACE.actions) - 1
    )
    fig, ax = renderer.render_snapshot(
        captured.snapshot(), last_action=last_action, events=capture_events
    )
    ring = next(
        patch for patch in ax.patches if patch.get_gid() == "event-capture-city-0"
    )
    assert isinstance(ring, Circle)
    assert ring.center == hex_center(3, 3)
    assert not any(patch.get_gid() == "event-damage-city-0" for patch in ax.patches)
    assert not any(patch.get_gid() == "event-damage-unit-1" for patch in ax.patches)
    assert "Status: City Captured" in "\n".join(hud_texts(fig))
    assert "captured city 0" in "\n".join(hud_texts(fig))
    assert not any("wall" in text.get_text().lower() for text in ax.texts)
    fig.clear()


def test_reusing_supplied_axes_replaces_map_and_hud_artists() -> None:
    renderer = DebugRenderer()
    opening = make_initial_siege().snapshot()
    fig, ax = renderer.render_snapshot(opening)
    first = (len(ax.patches), len(ax.texts), len(hud_texts(fig)), len(fig.axes))
    renderer.render_snapshot(opening, ax=ax)
    second = (len(ax.patches), len(ax.texts), len(hud_texts(fig)), len(fig.axes))
    assert first == second
    assert len(fig.axes) == 2
    moved, action, events = after_action(INITIAL_VICTORY_TRACE, 0)
    renderer.render_snapshot(moved.snapshot(), ax=ax, last_action=action, events=events)
    assert any(patch.get_gid() == "event-move-unit-0" for patch in ax.patches)
    renderer.render_snapshot(opening, ax=ax)
    assert not any(patch.get_gid() == "event-move-unit-0" for patch in ax.patches)
    assert len(fig.axes) == 2
    fig.clear()


def test_rgb_array_is_stable_uint8_rgb_and_frames_change_with_state() -> None:
    renderer = DebugRenderer(figsize=(11, 7), dpi=100)
    opening = make_initial_siege().snapshot()
    first = renderer.render_rgb_array(opening)
    second = renderer.render_rgb_array(opening)
    assert first.dtype == np.uint8
    assert first.shape == (700, 1100, 3)
    assert np.array_equal(first, second)
    attacked, action, events = after_action(INITIAL_VICTORY_TRACE, 1)
    damaged = renderer.render_rgb_array(
        attacked.snapshot(), last_action=action, events=events
    )
    assert damaged.shape == first.shape
    assert not np.array_equal(first, damaged)


def test_save_png_requires_explicit_path_and_releases_owned_figure(tmp_path) -> None:
    renderer = DebugRenderer(figsize=(8, 6), dpi=100)
    snapshot = make_initial_siege().snapshot()
    target = tmp_path / "opening.png"
    figure_numbers_before = plt.get_fignums()
    assert list(tmp_path.iterdir()) == []
    assert renderer.save_png(snapshot, target) == target
    for _ in range(2):
        renderer.render_rgb_array(snapshot)
        renderer.save_png(snapshot, target)
    assert plt.get_fignums() == figure_numbers_before
    assert struct.unpack(">II", target.read_bytes()[16:24]) == (800, 600)
    assert [path.name for path in tmp_path.iterdir()] == ["opening.png"]
    with pytest.raises(ValueError, match=".png"):
        renderer.save_png(snapshot, tmp_path / "bad.jpg")
    assert snapshot == make_initial_siege().snapshot()
