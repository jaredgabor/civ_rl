"""Headless static hex renderer of immutable scene records."""

import math

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Polygon

from engine.geometry import hex_center, hex_vertices, shared_hex_edge
from engine.types import Feature, Owner, Terrain, UnitKind
from render.scene import Scene


class HexMapRenderer:
    """Render scene layers without reading or mutating live game state."""

    TERRAIN_COLORS = {
        Terrain.OCEAN: "#78b6dc",
        Terrain.PLAINS: "#d7e9a6",
        Terrain.HILLS: "#c7a87a",
        Terrain.MOUNTAINS: "#a0a8af",
    }
    WOODS_COLORS = {
        Terrain.PLAINS: "#78ad74",
        Terrain.HILLS: "#5d886c",
    }
    OWNER_COLORS = {Owner.ATTACKER: "#235a87", Owner.DEFENDER: "#ad4444"}
    UNIT_GLYPHS = {
        UnitKind.WARRIOR: "W",
        UnitKind.SLINGER: "S",
        UnitKind.ARCHER: "A",
    }

    def __init__(
        self,
        hex_size: float = 1.0,
        figsize: tuple[float, float] = (9.0, 7.0),
        dpi: int = 100,
    ) -> None:
        if not math.isfinite(hex_size) or hex_size <= 0:
            raise ValueError("hex_size must be positive and finite")
        if len(figsize) != 2 or any(not math.isfinite(v) or v <= 0 for v in figsize):
            raise ValueError("figsize must contain two positive finite numbers")
        if type(dpi) is not int or dpi <= 0:
            raise ValueError("dpi must be a positive integer")
        self.hex_size = float(hex_size)
        self.figsize = tuple(float(v) for v in figsize)
        self.dpi = dpi

    def tile_center(self, row: int, col: int) -> tuple[float, float]:
        return hex_center(row, col, self.hex_size)

    def tile_vertices(self, row: int, col: int) -> tuple[tuple[float, float], ...]:
        return hex_vertices((row, col), self.hex_size)

    def render(self, scene: Scene, ax=None, show_tile_coords: bool = False):
        """Return (figure, axes); caller owns a supplied axes or returned figure."""
        if not isinstance(scene, Scene):
            raise TypeError("render expects an immutable Scene")
        if ax is None:
            fig = Figure(figsize=self.figsize, dpi=self.dpi)
            FigureCanvasAgg(fig)
            ax = fig.add_axes((0.035, 0.04, 0.93, 0.92))
        else:
            fig = ax.figure
            ax.clear()

        size = self.hex_size
        for tile in scene.tiles:
            face = (
                self.WOODS_COLORS[tile.terrain]
                if tile.feature == Feature.WOODS
                else self.TERRAIN_COLORS[tile.terrain]
            )
            ax.add_patch(
                Polygon(
                    hex_vertices(tile.position, size),
                    closed=True,
                    facecolor=face,
                    edgecolor="#465049",
                    linewidth=0.9,
                    zorder=1,
                )
            )
            if show_tile_coords:
                cx, cy = hex_center(*tile.position, size)
                ax.text(
                    cx + 0.42 * size,
                    cy - 0.69 * size,
                    f"{tile.position[0]},{tile.position[1]}",
                    color="#334155",
                    fontsize=6,
                    ha="center",
                    va="center",
                    zorder=2,
                )

        for a, b in scene.rivers:
            p1, p2 = shared_hex_edge(a, b, size)
            ax.plot(
                (p1[0], p2[0]),
                (p1[1], p2[1]),
                color="#1762bc",
                linewidth=4.5,
                solid_capstyle="round",
                zorder=3,
            )

        city_positions = {city.position for city in scene.cities}
        for city in scene.cities:
            cx, cy = hex_center(*city.position, size)
            ax.add_patch(
                Circle(
                    (cx, cy - 0.26 * size),
                    radius=0.27 * size,
                    facecolor=self.OWNER_COLORS[city.owner]
                    if city.active
                    else "#6b7280",
                    edgecolor="white",
                    linewidth=1.4,
                    zorder=4,
                )
            )
            ax.text(
                cx,
                cy - 0.26 * size,
                "C",
                color="white",
                fontsize=9,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=5,
            )
            status = "" if city.active else " captured"
            ax.text(
                cx,
                cy - 0.63 * size,
                f"C{city.id} {city.hp}/{city.max_hp}{status}",
                color="#111827",
                fontsize=7,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=5,
            )

        for unit in scene.units:
            cx, cy = hex_center(*unit.position, size)
            if not unit.alive:
                ax.text(
                    cx - 0.5 * size,
                    cy + 0.55 * size,
                    f"†{unit.id}",
                    color="#374151",
                    fontsize=8,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    zorder=4,
                )
                continue
            with_city = unit.position in city_positions
            marker_y = cy + (0.31 * size if with_city else 0.0)
            ax.add_patch(
                Circle(
                    (cx, marker_y),
                    radius=0.27 * size,
                    facecolor=self.OWNER_COLORS[unit.owner],
                    edgecolor="white",
                    linewidth=1.3,
                    zorder=6,
                )
            )
            ax.text(
                cx,
                marker_y,
                self.UNIT_GLYPHS[unit.kind],
                color="white",
                fontsize=9,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=7,
            )
            label_y = cy + (0.68 * size if with_city else 0.45 * size)
            ax.text(
                cx,
                label_y,
                f"U{unit.id} {unit.hp}/{unit.max_hp} MP{unit.movement_remaining}",
                color="#111827",
                fontsize=7,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=7,
            )

        centers = [hex_center(*tile.position, size) for tile in scene.tiles]
        xs, ys = zip(*centers, strict=True)
        margin = 1.2 * size
        ax.set_xlim(min(xs) - margin, max(xs) + margin)
        ax.set_ylim(max(ys) + margin, min(ys) - margin)
        ax.set_aspect("equal")
        ax.axis("off")
        return fig, ax
