"""Tactical HUD, event overlays, and non-blocking RGB/PNG rendering."""

import textwrap
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch

from debug.formatting import format_action, format_event
from engine.actions import (
    Action,
    CaptureEvent,
    DamageEvent,
    DeathEvent,
    Event,
    HealEvent,
    MoveEvent,
)
from engine.geometry import hex_center
from engine.state import StateSnapshot
from engine.types import Outcome, TargetKind
from render.map_renderer import HexMapRenderer
from render.scene import Scene, scene_from_snapshot


class DebugRenderer(HexMapRenderer):
    """Render an immutable frame; never save/show unless explicitly requested."""

    def __init__(
        self,
        hex_size: float = 1.0,
        figsize: tuple[float, float] = (11.0, 7.0),
        dpi: int = 100,
    ) -> None:
        super().__init__(hex_size=hex_size, figsize=figsize, dpi=dpi)

    def render_snapshot(
        self,
        snapshot: StateSnapshot,
        ax=None,
        *,
        last_action: Action | None = None,
        events: tuple[Event, ...] = (),
        selected_unit_id: int | None = None,
        show_tile_coords: bool = False,
    ):
        """Return (figure, map axes), reserving a right-side HUD panel.

        A supplied map axes is cleared and reused. Its figure gains at most one
        HUD axes, also cleared on every call; no prior frame artists accumulate.
        The caller owns the returned figure when using this method directly.
        ``selected_unit_id`` changes visual focus only; it never constrains
        which unit the game or a future agent may act with next.
        """
        scene = scene_from_snapshot(snapshot)
        selected = self._selected_unit(scene, last_action, selected_unit_id)
        fig, map_ax = self.render(scene, ax=ax, show_tile_coords=show_tile_coords)
        map_ax.set_position((0.025, 0.055, 0.69, 0.89))
        hud_ax = next(
            (item for item in fig.axes if item.get_label() == "civ-rl-hud"), None
        )
        if hud_ax is None:
            hud_ax = fig.add_axes((0.725, 0.055, 0.25, 0.89), label="civ-rl-hud")
        else:
            hud_ax.clear()

        self._draw_event_overlays(map_ax, scene, events)
        self._highlight_selected(map_ax, scene, selected)
        self._draw_hud(hud_ax, scene, last_action, events, selected)
        return fig, map_ax

    def render_rgb_array(
        self,
        snapshot: StateSnapshot,
        *,
        last_action: Action | None = None,
        events: tuple[Event, ...] = (),
        selected_unit_id: int | None = None,
        show_tile_coords: bool = False,
    ) -> np.ndarray:
        """Return an owned uint8 RGB array shaped (height, width, 3)."""
        fig, _ = self.render_snapshot(
            snapshot,
            last_action=last_action,
            events=events,
            selected_unit_id=selected_unit_id,
            show_tile_coords=show_tile_coords,
        )
        try:
            fig.canvas.draw()
            return np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        finally:
            fig.clear()

    def save_png(
        self,
        snapshot: StateSnapshot,
        path: str | Path,
        *,
        last_action: Action | None = None,
        events: tuple[Event, ...] = (),
        selected_unit_id: int | None = None,
        show_tile_coords: bool = False,
    ) -> Path:
        """Save exactly one requested PNG path and release the owned figure."""
        destination = Path(path)
        if destination.suffix.lower() != ".png":
            raise ValueError("save_png requires a .png path")
        fig, _ = self.render_snapshot(
            snapshot,
            last_action=last_action,
            events=events,
            selected_unit_id=selected_unit_id,
            show_tile_coords=show_tile_coords,
        )
        try:
            fig.savefig(destination, dpi=self.dpi, format="png")
        finally:
            fig.clear()
        return destination

    @staticmethod
    def _selected_unit(
        scene: Scene, last_action: Action | None, selected_unit_id: int | None
    ):
        by_id = {unit.id: unit for unit in scene.units}
        if selected_unit_id is not None:
            if selected_unit_id not in by_id:
                raise ValueError(f"unknown selected unit ID: {selected_unit_id}")
            return by_id[selected_unit_id]
        if last_action is not None and hasattr(last_action, "unit_id"):
            return by_id.get(last_action.unit_id)
        return next((unit for unit in scene.units if unit.alive), None)

    def _target_position(self, scene: Scene, kind: TargetKind, target_id: int):
        records = scene.cities if kind == TargetKind.CITY else scene.units
        return next((item.position for item in records if item.id == target_id), None)

    def _draw_event_overlays(self, ax, scene: Scene, events: tuple[Event, ...]) -> None:
        size = self.hex_size
        captured_unit_ids = {
            event.unit_id for event in events if isinstance(event, CaptureEvent)
        }
        for event in events:
            if isinstance(event, MoveEvent):
                source = hex_center(*event.source, size)
                destination = hex_center(*event.destination, size)
                arrow = FancyArrowPatch(
                    source,
                    destination,
                    arrowstyle="-|>",
                    mutation_scale=16,
                    linewidth=2.2,
                    color="#e5a100",
                    shrinkA=12,
                    shrinkB=12,
                    zorder=9,
                )
                arrow.set_gid(f"event-move-unit-{event.unit_id}")
                ax.add_patch(arrow)
            elif isinstance(event, (DamageEvent, HealEvent)):
                if isinstance(event, DamageEvent) and (
                    event.amount == 0
                    or (
                        event.target_kind == TargetKind.UNIT
                        and event.target_id in captured_unit_ids
                    )
                ):
                    # A zero-HP city did not lose HP. A capturing unit has
                    # changed tiles by the time this snapshot is drawn.
                    continue
                position = self._target_position(
                    scene, event.target_kind, event.target_id
                )
                if position is None:
                    continue
                center = hex_center(*position, size)
                effect = "damage" if isinstance(event, DamageEvent) else "heal"
                ring = Circle(
                    center,
                    radius=0.46 * size,
                    fill=False,
                    edgecolor="#dc2626" if effect == "damage" else "#16a34a",
                    linewidth=2.5,
                    zorder=8,
                )
                ring.set_gid(
                    f"event-{effect}-{event.target_kind.value}-{event.target_id}"
                )
                ax.add_patch(ring)
            elif isinstance(event, DeathEvent):
                cx, cy = hex_center(*event.position, size)
                marker = ax.text(
                    cx,
                    cy,
                    "×",
                    color="#dc2626",
                    fontsize=23,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    zorder=10,
                )
                marker.set_gid(f"event-death-unit-{event.unit_id}")
            elif isinstance(event, CaptureEvent):
                ring = Circle(
                    hex_center(*event.position, size),
                    radius=0.56 * size,
                    fill=False,
                    edgecolor="#e5a100",
                    linewidth=3.0,
                    zorder=9,
                )
                ring.set_gid(f"event-capture-city-{event.city_id}")
                ax.add_patch(ring)

    def _highlight_selected(self, ax, scene: Scene, unit) -> None:
        if unit is None:
            return
        size = self.hex_size
        cx, cy = hex_center(*unit.position, size)
        if unit.alive:
            if any(city.position == unit.position for city in scene.cities):
                cy += 0.31 * size
            ring = Circle(
                (cx, cy),
                radius=0.34 * size,
                fill=False,
                edgecolor="#f5bc25",
                linewidth=2.0,
                zorder=8,
            )
            ring.set_gid(f"selected-unit-{unit.id}")
            ax.add_patch(ring)
        else:
            marker = ax.text(
                cx,
                cy,
                "×",
                color="#dc2626",
                fontsize=23,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=10,
            )
            marker.set_gid(f"selected-dead-unit-{unit.id}")

    @staticmethod
    def _draw_hud(
        ax, scene: Scene, last_action: Action | None, events, selected
    ) -> None:
        ax.set_facecolor("#17243a")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks(())
        ax.set_yticks(())
        for spine in ax.spines.values():
            spine.set_visible(False)

        def label(
            y: float,
            value: str,
            *,
            size: int = 10,
            color: str = "#f8fafc",
            bold: bool = False,
        ):
            ax.text(
                0.07,
                y,
                value,
                transform=ax.transAxes,
                ha="left",
                va="top",
                color=color,
                fontsize=size,
                fontweight="bold" if bold else "normal",
            )

        status = (
            "Ongoing"
            if scene.outcome is None
            else scene.outcome.value.replace("_", " ").title()
        )
        status_color = (
            "#7dd3fc"
            if scene.outcome is None
            else ("#86efac" if scene.outcome == Outcome.CITY_CAPTURED else "#fca5a5")
        )
        mode = (
            "COMBAT"
            if not scene.cities
            else "CITY RACE"
            if len(scene.cities) == 2
            else "SIEGE"
        )
        label(0.97, f"CIV-RL  /  {mode}", size=12, color="#93c5fd", bold=True)
        label(0.88, f"Turn {scene.turn} / {scene.turn_limit}", size=11, bold=True)
        label(0.82, f"Active: {scene.active_owner.name.title()}")
        label(0.76, f"Status: {status}", color=status_color, bold=True)
        for index, city in enumerate(scene.cities[:2]):
            city_state = "Captured" if not city.active else "Active"
            label(
                0.70 - 0.07 * index,
                f"City C{city.id}: {city.hp}/{city.max_hp} HP",
                bold=True,
            )
            label(0.66 - 0.07 * index, city_state, size=9, color="#cbd5e1")

        label(0.51, "UNIT DETAIL (DISPLAY ONLY)", size=9, color="#93c5fd", bold=True)
        if selected is None:
            label(0.47, "None", size=9)
        else:
            label(
                0.47,
                f"U{selected.id} {selected.kind.name.title()} / {selected.owner.name.title()}",
                size=9,
            )
            label(
                0.42,
                f"HP {selected.hp}/{selected.max_hp}   MP {selected.movement_remaining}",
                size=9,
            )
            activity = (
                "Dead"
                if not selected.alive
                else (
                    "Attacked"
                    if selected.attacked
                    else "Moved"
                    if selected.moved
                    else "Fortified"
                    if selected.fortified
                    else "Ready"
                )
            )
            label(
                0.37, activity, size=9, color="#fcd34d" if selected.alive else "#fca5a5"
            )

        label(0.30, "LAST ACTION", size=9, color="#93c5fd", bold=True)
        action_text = "None" if last_action is None else format_action(last_action)
        label(0.26, textwrap.fill(action_text, width=31), size=8)
        label(0.18, "EVENTS", size=9, color="#93c5fd", bold=True)
        if events:
            summaries = [
                format_event(event).split("] ", 1)[-1] for event in events[-3:]
            ]
            event_text = "\n".join(
                "• " + textwrap.fill(item, width=29) for item in summaries
            )
        else:
            event_text = (
                "None"
                if scene.last_event_repr is None
                else textwrap.fill(scene.last_event_repr, width=29)
            )
        label(0.14, event_text, size=8)
