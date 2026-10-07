"""Pure odd-row, pointy-top hex geometry in scale-independent world units."""

import math

from engine.types import Coordinate


def _check_size(size: float) -> float:
    if isinstance(size, bool) or not isinstance(size, (int, float)):
        raise ValueError("hex size must be positive and finite")
    if not math.isfinite(size) or size <= 0:
        raise ValueError("hex size must be positive and finite")
    return float(size)


def hex_center(row: int, col: int, size: float = 1.0) -> tuple[float, float]:
    """Center of an odd-row offset tile; odd rows shift right half a hex width."""
    if type(row) is not int or type(col) is not int or row < 0 or col < 0:
        raise ValueError("row and col must be nonnegative integers")
    size = _check_size(size)
    return math.sqrt(3) * size * (col + 0.5 * (row & 1)), 1.5 * size * row


def hex_vertices(
    coord: Coordinate, size: float = 1.0
) -> tuple[tuple[float, float], ...]:
    """Clockwise vertices starting at the upper tip."""
    cx, cy = hex_center(*coord, size=size)
    xoff = math.sqrt(3) * size / 2
    half = size / 2
    return (
        (cx, cy + size),
        (cx + xoff, cy + half),
        (cx + xoff, cy - half),
        (cx, cy - size),
        (cx - xoff, cy - half),
        (cx - xoff, cy + half),
    )


def shared_hex_edge(
    a: Coordinate, b: Coordinate, size: float = 1.0
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Exact geometric edge of neighboring hexes, independent of edge order."""
    _check_size(size)
    if a == b:
        raise ValueError("a tile does not share an edge with itself")
    a, b = sorted((a, b))
    vertices_a, vertices_b = hex_vertices(a, size), hex_vertices(b, size)
    tolerance = 1e-9 * size
    shared = [
        vertex_a
        for vertex_a in vertices_a
        if any(math.dist(vertex_a, vertex_b) <= tolerance for vertex_b in vertices_b)
    ]
    if len(shared) != 2:
        raise ValueError("tiles must be neighbors to share a hex edge")
    return tuple(sorted(shared))
