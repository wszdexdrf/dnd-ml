"""Layer 1 (spatial): the 2D battle grid.

5-ft squares on integer coordinates. Square ``(x, y)`` occupies the unit cell
``[x, x+1] x [y, y+1]``; its center is ``(x+0.5, y+0.5)`` and its corners are the
integer lattice points. Per-tile flags drive movement and line-of-sight. The
grid is fully serializable so a scenario *is* a serialized state.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum, StrEnum

Cell = tuple[int, int]
FEET_PER_SQUARE = 5


class Terrain(StrEnum):
    """Named tile presets for convenient scenario authoring."""

    OPEN = "open"
    DIFFICULT = "difficult"  # passable, costs double movement (rubble, mud)
    WALL = "wall"            # blocks movement and line of sight
    OBSTACLE = "obstacle"    # blocks movement and LoS but is short -> grants cover
    HAZARD = "hazard"        # passable difficult terrain that hurts (lava edge, caltrops)


@dataclass(frozen=True)
class Tile:
    passable: bool = True
    difficult: bool = False
    blocks_movement: bool = False
    blocks_los: bool = False
    hazard: bool = False

    @classmethod
    def from_terrain(cls, terrain: Terrain) -> Tile:
        return {
            Terrain.OPEN: cls(),
            Terrain.DIFFICULT: cls(difficult=True),
            Terrain.WALL: cls(passable=False, blocks_movement=True, blocks_los=True),
            Terrain.OBSTACLE: cls(passable=False, blocks_movement=True, blocks_los=True),
            Terrain.HAZARD: cls(difficult=True, hazard=True),
        }[terrain]


class Cover(IntEnum):
    NONE = 0
    HALF = 2            # +2 AC
    THREE_QUARTERS = 5  # +5 AC
    TOTAL = 99          # cannot be targeted


def chebyshev(a: Cell, b: Cell) -> int:
    """5e movement / range distance in feet (diagonals cost the same as
    orthogonals under the simplified Chebyshev rule)."""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1])) * FEET_PER_SQUARE


class Grid:
    """A rectangular battlefield. Non-``OPEN`` tiles are stored sparsely."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._tiles: dict[Cell, Tile] = {}

    # -- construction -------------------------------------------------------

    def set_terrain(self, cell: Cell, terrain: Terrain) -> None:
        tile = Tile.from_terrain(terrain)
        if tile == Tile():
            self._tiles.pop(cell, None)
        else:
            self._tiles[cell] = tile

    def set_tile(self, cell: Cell, tile: Tile) -> None:
        if tile == Tile():
            self._tiles.pop(cell, None)
        else:
            self._tiles[cell] = tile

    def fill_rect(self, x0: int, y0: int, x1: int, y1: int, terrain: Terrain) -> None:
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                self.set_terrain((x, y), terrain)

    # -- queries ------------------------------------------------------------

    def tile(self, cell: Cell) -> Tile:
        return self._tiles.get(cell, Tile())

    def in_bounds(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height

    def passable(self, cell: Cell) -> bool:
        return self.in_bounds(cell) and self.tile(cell).passable

    def difficult(self, cell: Cell) -> bool:
        return self.tile(cell).difficult

    def hazard(self, cell: Cell) -> bool:
        return self.tile(cell).hazard

    def blocks_los(self, cell: Cell) -> bool:
        return self.tile(cell).blocks_los

    # -- line of sight & cover ---------------------------------------------

    def has_line_of_sight(self, a: Cell, b: Cell) -> bool:
        """True if no LoS-blocking tile lies strictly between the centers of
        ``a`` and ``b``."""
        if a == b:
            return True
        for cell in _segment_cells((a[0] + 0.5, a[1] + 0.5), (b[0] + 0.5, b[1] + 0.5)):
            if cell in (a, b):
                continue
            if self.blocks_los(cell):
                return False
        return True

    def cover_between(self, attacker: Cell, target: Cell) -> Cover:
        """Approximate the DMG corner rule: trace all 16 attacker-corner to
        target-corner rays and grade cover by the fraction obstructed. Using
        corners (not centers) avoids a single pillar reading as total cover —
        some grazing sightline always remains unless a true wall blocks every
        ray.
        """
        if attacker == target:
            return Cover.NONE
        ax, ay = attacker
        tx, ty = target
        a_corners = [(ax, ay), (ax + 1, ay), (ax, ay + 1), (ax + 1, ay + 1)]
        t_corners = [(tx, ty), (tx + 1, ty), (tx, ty + 1), (tx + 1, ty + 1)]
        blocked = 0
        for src in a_corners:
            for dst in t_corners:
                for cell in _segment_cells(src, dst):
                    if cell in (attacker, target):
                        continue
                    if self.blocks_los(cell):
                        blocked += 1
                        break
        ratio = blocked / 16.0
        if ratio == 0:
            return Cover.NONE
        if ratio <= 0.5:
            return Cover.HALF
        if ratio < 1.0:
            return Cover.THREE_QUARTERS
        return Cover.TOTAL

    # -- serialization ------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "tiles": [
                {
                    "cell": [c[0], c[1]],
                    "passable": t.passable,
                    "difficult": t.difficult,
                    "blocks_movement": t.blocks_movement,
                    "blocks_los": t.blocks_los,
                    "hazard": t.hazard,
                }
                for c, t in sorted(self._tiles.items())
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Grid:
        grid = cls(data["width"], data["height"])
        for entry in data.get("tiles", []):
            c = (entry["cell"][0], entry["cell"][1])
            grid._tiles[c] = Tile(
                passable=entry["passable"],
                difficult=entry["difficult"],
                blocks_movement=entry["blocks_movement"],
                blocks_los=entry["blocks_los"],
                hazard=entry["hazard"],
            )
        return grid

    def copy(self) -> Grid:
        clone = Grid(self.width, self.height)
        clone._tiles = {c: replace(t) for c, t in self._tiles.items()}
        return clone


def _segment_cells(p0: tuple[float, float], p1: tuple[float, float]) -> list[Cell]:
    """Amanatides & Woo grid traversal: integer cells an open segment crosses,
    from ``p0`` to ``p1`` inclusive of both endpoint cells."""
    x0, y0 = p0
    x1, y1 = p1
    cx, cy = int(x0 // 1), int(y0 // 1)
    end_cx, end_cy = int(x1 // 1), int(y1 // 1)
    dx = x1 - x0
    dy = y1 - y0

    step_x = 1 if dx > 0 else -1
    step_y = 1 if dy > 0 else -1

    cells: list[Cell] = [(cx, cy)]

    t_max_x = float("inf")
    t_delta_x = float("inf")
    if dx != 0:
        next_x = cx + (1 if dx > 0 else 0)
        t_max_x = (next_x - x0) / dx
        t_delta_x = abs(1.0 / dx)

    t_max_y = float("inf")
    t_delta_y = float("inf")
    if dy != 0:
        next_y = cy + (1 if dy > 0 else 0)
        t_max_y = (next_y - y0) / dy
        t_delta_y = abs(1.0 / dy)

    guard = 0
    max_steps = abs(end_cx - cx) + abs(end_cy - cy) + 2
    while (cx, cy) != (end_cx, end_cy) and guard <= max_steps:
        guard += 1
        if t_max_x < t_max_y:
            t_max_x += t_delta_x
            cx += step_x
        elif t_max_y < t_max_x:
            t_max_y += t_delta_y
            cy += step_y
        else:  # exact diagonal crossing through a corner
            t_max_x += t_delta_x
            t_max_y += t_delta_y
            cx += step_x
            cy += step_y
        cells.append((cx, cy))
    return cells
