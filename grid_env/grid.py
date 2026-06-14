"""Layer 1 (spatial): the 2D battle grid.

5-ft squares on integer coordinates. Square ``(x, y)`` occupies the unit cell
``[x, x+1] x [y, y+1]``; its center is ``(x+0.5, y+0.5)`` and its corners are the
integer lattice points. Per-tile flags drive movement and line-of-sight. The
grid is fully serializable so a scenario *is* a serialized state.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum, StrEnum

import numpy as np

Cell = tuple[int, int]
FEET_PER_SQUARE = 5

# Corner offsets of a unit cell, shared by the cover ray-tracer.
_CORNERS = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.int64)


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
        # Cells that block line of sight, denormalized from ``_tiles`` so the
        # hottest query (``blocks_los``) is a set membership test rather than a
        # dict lookup + ``Tile`` construction.
        self._los_blockers: set[Cell] = set()
        # Memoized LoS / cover between cell pairs. These are pure functions of the
        # static terrain: creatures do NOT occlude in this model (see
        # ``resolver``/``actions`` call sites), so a result stays valid for the
        # whole episode and is only cleared when terrain is edited. This is the
        # single biggest MCTS win — the same anchor/target pairs recur across
        # thousands of rollouts over an unchanging grid.
        self._los_cache: dict[tuple[Cell, Cell], bool] = {}
        self._cover_cache: dict[tuple[Cell, Cell], Cover] = {}
        # Dense (W, H) arrays for vectorized cover / pathfinding, built lazily.
        self._occ_arr: np.ndarray | None = None
        self._terrain_arr: tuple[np.ndarray, np.ndarray] | None = None

    # -- construction -------------------------------------------------------

    def set_terrain(self, cell: Cell, terrain: Terrain) -> None:
        self._store_tile(cell, Tile.from_terrain(terrain))

    def set_tile(self, cell: Cell, tile: Tile) -> None:
        self._store_tile(cell, tile)

    def _store_tile(self, cell: Cell, tile: Tile) -> None:
        if tile == Tile():
            self._tiles.pop(cell, None)
            self._los_blockers.discard(cell)
        else:
            self._tiles[cell] = tile
            if tile.blocks_los:
                self._los_blockers.add(cell)
            else:
                self._los_blockers.discard(cell)
        self._invalidate_geometry_cache()

    def _invalidate_geometry_cache(self) -> None:
        """Terrain changed, so memoized LoS / cover are stale."""
        self._los_cache.clear()
        self._cover_cache.clear()
        self._occ_arr = None
        self._terrain_arr = None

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
        return cell in self._los_blockers

    def occlusion_grid(self) -> np.ndarray:
        """Dense ``(W, H)`` bool array, True where a tile blocks line of sight.
        Built lazily and reused until terrain changes."""
        if self._occ_arr is None:
            arr = np.zeros((self.width, self.height), dtype=bool)
            for (x, y) in self._los_blockers:
                if 0 <= x < self.width and 0 <= y < self.height:
                    arr[x, y] = True
            self._occ_arr = arr
        return self._occ_arr

    def terrain_grids(self) -> tuple[np.ndarray, np.ndarray]:
        """Dense ``(W, H)`` ``(passable, difficult)`` bool arrays for vectorized
        pathfinding. Built lazily and reused until terrain changes."""
        if self._terrain_arr is None:
            passable = np.ones((self.width, self.height), dtype=bool)
            difficult = np.zeros((self.width, self.height), dtype=bool)
            for (x, y), t in self._tiles.items():
                if 0 <= x < self.width and 0 <= y < self.height:
                    passable[x, y] = t.passable
                    difficult[x, y] = t.difficult
            self._terrain_arr = (passable, difficult)
        return self._terrain_arr

    # -- line of sight & cover ---------------------------------------------

    def has_line_of_sight(self, a: Cell, b: Cell) -> bool:
        """True if no LoS-blocking tile lies strictly between the centers of
        ``a`` and ``b``. Memoized over the static terrain (and symmetric)."""
        if a == b:
            return True
        cached = self._los_cache.get((a, b))
        if cached is not None:
            return cached
        result = self._compute_los(a, b)
        self._los_cache[(a, b)] = result
        self._los_cache[(b, a)] = result  # LoS is symmetric
        return result

    def _compute_los(self, a: Cell, b: Cell) -> bool:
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
        ray. Memoized over the static terrain; delegates to the vectorized
        tracer so single and batched queries agree bucket-for-bucket.
        """
        if attacker == target:
            return Cover.NONE
        cached = self._cover_cache.get((attacker, target))
        if cached is not None:
            return cached
        val = int(self.cover_from_anchors(np.asarray([attacker], dtype=np.int64), target)[0])
        result = Cover(val)
        self._cover_cache[(attacker, target)] = result
        return result

    def cover_from_anchors(self, anchors: np.ndarray, target: Cell) -> np.ndarray:
        """Vectorized DMG corner-rule cover for many attacker anchors against one
        target cell. Returns an int array of ``Cover`` values aligned with
        ``anchors`` — equivalent, bucket-for-bucket, to calling ``cover_between``
        from each anchor, but in a handful of array ops instead of N x 16 Python
        ray traces.

        Each anchor casts 16 corner-to-corner rays at the target; a ray is
        obstructed if any interior cell (excluding the anchor's and target's own
        cells) blocks LoS. The Amanatides & Woo traversal is run for all rays in
        lockstep, so results match the scalar tracer cell-for-cell.
        """
        occ = self.occlusion_grid()
        anchors = np.asarray(anchors, dtype=np.int64)
        n = anchors.shape[0]
        tx, ty = int(target[0]), int(target[1])

        a_corners = anchors[:, None, :] + _CORNERS[None, :, :]                  # (N, 4, 2)
        t_corners = np.array([tx, ty], dtype=np.int64) + _CORNERS               # (4, 2)
        src = np.broadcast_to(a_corners[:, :, None, :], (n, 4, 4, 2)).reshape(n * 16, 2).astype(np.float64)
        dst = np.broadcast_to(t_corners[None, None, :, :], (n, 4, 4, 2)).reshape(n * 16, 2).astype(np.float64)
        # each of the R rays belongs to an anchor; its own + the target cell never count
        own_x = np.repeat(anchors[:, 0], 16)
        own_y = np.repeat(anchors[:, 1], 16)

        ray_blocked = self._trace_rays_blocked(src, dst, occ, own_x, own_y, tx, ty)
        count = ray_blocked.reshape(n, 16).sum(axis=1)                          # (N,) in 0..16

        cover = np.full(n, int(Cover.THREE_QUARTERS), dtype=np.int64)
        cover[count <= 8] = int(Cover.HALF)
        cover[count == 0] = int(Cover.NONE)
        cover[count == 16] = int(Cover.TOTAL)
        cover[(anchors[:, 0] == tx) & (anchors[:, 1] == ty)] = int(Cover.NONE)
        return cover

    @staticmethod
    def _trace_rays_blocked(
        src: np.ndarray, dst: np.ndarray, occ: np.ndarray,
        own_x: np.ndarray, own_y: np.ndarray, tx: int, ty: int,
    ) -> np.ndarray:
        """Vectorized Amanatides & Woo: for each ray ``src[i] -> dst[i]`` (float
        endpoints), return True if any traversed cell blocks LoS, ignoring each
        ray's own anchor cell and the shared target cell. Mirrors ``_segment_cells``
        exactly, stepping both axes on an exact diagonal crossing."""
        w, h = occ.shape
        x0, y0 = src[:, 0], src[:, 1]
        x1, y1 = dst[:, 0], dst[:, 1]
        cx = np.floor(x0).astype(np.int64)
        cy = np.floor(y0).astype(np.int64)
        ex = np.floor(x1).astype(np.int64)
        ey = np.floor(y1).astype(np.int64)
        dx = x1 - x0
        dy = y1 - y0

        inf = np.inf
        step_x = np.where(dx > 0, 1, -1)
        step_y = np.where(dy > 0, 1, -1)
        with np.errstate(divide="ignore", invalid="ignore"):
            next_x = cx + (dx > 0)
            t_max_x = np.where(dx != 0, (next_x - x0) / dx, inf)
            t_delta_x = np.where(dx != 0, np.abs(1.0 / dx), inf)
            next_y = cy + (dy > 0)
            t_max_y = np.where(dy != 0, (next_y - y0) / dy, inf)
            t_delta_y = np.where(dy != 0, np.abs(1.0 / dy), inf)

        blocked = np.zeros(src.shape[0], dtype=bool)
        active = np.ones(src.shape[0], dtype=bool)
        # per-ray guard, mirroring _segment_cells: at most this many steps past start
        max_steps = np.abs(ex - cx) + np.abs(ey - cy) + 2

        def check(act: np.ndarray) -> None:
            in_b = (cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)
            not_own = ~(((cx == own_x) & (cy == own_y)) | ((cx == tx) & (cy == ty)))
            sel = act & in_b & not_own
            if sel.any():
                hit = np.zeros_like(blocked)
                hit[sel] = occ[cx[sel], cy[sel]]
                blocked[:] = blocked | hit

        check(active)                                   # the start cell
        step_count = 0
        while True:
            active &= ~((cx == ex) & (cy == ey))        # reached the end cell
            active &= step_count <= max_steps            # guard cutoff (matches _segment_cells)
            if not active.any():
                break
            step_x_now = active & (t_max_x <= t_max_y)
            step_y_now = active & (t_max_y <= t_max_x)
            cx = np.where(step_x_now, cx + step_x, cx)
            t_max_x = np.where(step_x_now, t_max_x + t_delta_x, t_max_x)
            cy = np.where(step_y_now, cy + step_y, cy)
            t_max_y = np.where(step_y_now, t_max_y + t_delta_y, t_max_y)
            step_count += 1
            check(active)                               # the newly entered cell
        return blocked

    def _compute_cover(self, attacker: Cell, target: Cell) -> Cover:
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
        grid._los_blockers = {c for c, t in grid._tiles.items() if t.blocks_los}
        return grid

    def __deepcopy__(self, memo: dict) -> Grid:
        # Terrain is immutable during combat, so every deep-copied game state can
        # safely share one grid instance. This skips ~45k dict copies during MCTS
        # *and* lets the LoS/cover cache accumulate hits across all rollouts.
        return self

    def copy(self) -> Grid:
        clone = Grid(self.width, self.height)
        clone._tiles = {c: replace(t) for c, t in self._tiles.items()}
        clone._los_blockers = set(self._los_blockers)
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
