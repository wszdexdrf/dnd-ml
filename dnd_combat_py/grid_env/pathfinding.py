"""Layer 2 (pathfinding): OA- and difficult-terrain-aware routing.

The LLM only picks a tactical *intent*; the planner resolves it to a concrete
path. So the path quality is on us, not the model: if pathfinding ignored
opportunity attacks the spatial abstraction would leak (the model couldn't fix a
bad route). Edge costs therefore encode both double-cost difficult terrain and a
penalty for provoking an opportunity attack, while the returned ``provokers``
list reports the true distinct set of enemies that would get a reaction.

Per-cell predicates (footprint validity, entry cost, threatened-anchor tests) are
precomputed once per query as dense arrays via vectorized sliding-window
reductions, so the heap loop only does O(1) array lookups. The graph search
itself stays an exact Dijkstra, so paths and provokers are unchanged.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from grid_env.grid import FEET_PER_SQUARE, Grid

Cell = tuple[int, int]

# How many "feet" of cost a provoked opportunity attack is worth to the router.
# High enough to detour around a single threatener, low enough not to walk into a
# wall to avoid one.
OA_PENALTY = 15

_DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


@dataclass
class PathResult:
    cells: list[Cell]          # anchor positions, start -> goal inclusive
    cost: int                  # movement feet actually spent
    provokers: list[str]       # cids of enemies that get an opportunity attack

    @property
    def steps(self) -> int:
        return len(self.cells) - 1


def _window_reduce(arr: np.ndarray, footprint: int, op: str) -> np.ndarray:
    """Footprint-aware sliding window: ``out[x, y] = reduce(arr[x:x+F, y:y+F])``
    with ``op`` either "all" (AND) or "any" (OR). Anchors whose footprint runs off
    the grid reduce to False (out-of-bounds cells contribute False)."""
    w, h = arr.shape
    out = np.ones((w, h), dtype=bool) if op == "all" else np.zeros((w, h), dtype=bool)
    for dx in range(footprint):
        for dy in range(footprint):
            shifted = np.zeros((w, h), dtype=bool)
            shifted[: w - dx, : h - dy] = arr[dx:, dy:]
            if op == "all":
                out &= shifted
            else:
                out |= shifted
    return out


def _zone_array(grid: Grid, zone: set[Cell]) -> np.ndarray:
    arr = np.zeros((grid.width, grid.height), dtype=bool)
    for (zx, zy) in zone:
        if 0 <= zx < grid.width and 0 <= zy < grid.height:
            arr[zx, zy] = True
    return arr


def dijkstra(
    grid: Grid,
    start: Cell,
    footprint: int,
    blocked: set[Cell],
    threat_zones: dict[str, set[Cell]],
    budget: int,
) -> dict[Cell, PathResult]:
    """Single-source shortest movement to every anchor reachable within ``budget``
    feet, OA-aware. Returns a map of anchor -> PathResult (excluding ``start``)."""
    w, h = grid.width, grid.height
    passable, difficult = grid.terrain_grids()

    free = passable.copy()
    for (bx, by) in blocked:
        if 0 <= bx < w and 0 <= by < h:
            free[bx, by] = False
    valid = _window_reduce(free, footprint, "all")           # anchor footprint all free
    diff_any = _window_reduce(difficult, footprint, "any")   # footprint touches difficult terrain

    cids = list(threat_zones)
    # (K, W, H) footprint-aware "this anchor is in enemy k's reach" stack
    if cids:
        threat = np.stack([_window_reduce(_zone_array(grid, threat_zones[c]), footprint, "any") for c in cids])
    else:
        threat = np.zeros((0, w, h), dtype=bool)

    sx, sy = start
    # priority by penalized cost (OA-aware routing); track true movement cost
    # separately so the budget is spent only on actual feet moved.
    pq: list[tuple[int, int, Cell]] = [(0, 0, start)]
    best_pen: dict[Cell, int] = {start: 0}
    real_cost: dict[Cell, int] = {start: 0}
    came_from: dict[Cell, Cell] = {}

    inf = float("inf")
    while pq:
        pen, rc, cell = heapq.heappop(pq)
        if pen > best_pen.get(cell, inf):
            continue
        cx, cy = cell
        cur_threat = threat[:, cx, cy] if cids else None
        for dx, dy in _DIRS:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < w and 0 <= ny < h) or not valid[nx, ny]:
                continue
            move_cost = FEET_PER_SQUARE * (2 if diff_any[nx, ny] else 1)
            nxt_real = rc + move_cost
            if nxt_real > budget:
                continue
            provoke_pen = 0
            if cids:
                # provoke enemy k iff we leave its reach this step (in it now, not next)
                provoke_pen = OA_PENALTY * int(np.count_nonzero(cur_threat & ~threat[:, nx, ny]))
            new_pen = pen + move_cost + provoke_pen
            nxt = (nx, ny)
            if new_pen < best_pen.get(nxt, inf):
                best_pen[nxt] = new_pen
                real_cost[nxt] = nxt_real
                came_from[nxt] = cell
                heapq.heappush(pq, (new_pen, nxt_real, nxt))

    results: dict[Cell, PathResult] = {}
    for cell, cost in real_cost.items():
        if cell == start:
            continue
        path = _reconstruct(came_from, start, cell)
        results[cell] = PathResult(cells=path, cost=cost, provokers=_provokers(path, threat, cids))
    return results


def find_path(
    grid: Grid,
    start: Cell,
    goal: Cell,
    footprint: int,
    blocked: set[Cell],
    threat_zones: dict[str, set[Cell]],
    budget: int,
) -> PathResult | None:
    reachable = dijkstra(grid, start, footprint, blocked, threat_zones, budget)
    return reachable.get(goal)


# -- helpers ---------------------------------------------------------------


def _reconstruct(came_from: dict[Cell, Cell], start: Cell, goal: Cell) -> list[Cell]:
    path = [goal]
    while path[-1] != start:
        path.append(came_from[path[-1]])
    path.reverse()
    return path


def _provokers(path: list[Cell], threat: np.ndarray, cids: list[str]) -> list[str]:
    """Distinct enemies whose reach the mover leaves at some step (each gets one
    opportunity attack at most)."""
    if not cids:
        return []
    px = np.fromiter((c[0] for c in path), dtype=np.int64, count=len(path))
    py = np.fromiter((c[1] for c in path), dtype=np.int64, count=len(path))
    along = threat[:, px, py]                       # (K, L) threatened at each path cell
    leaves = along[:, :-1] & ~along[:, 1:]          # (K, L-1) left enemy k's reach this step
    provoked = leaves.any(axis=1)                   # (K,)
    return sorted(cids[k] for k in range(len(cids)) if provoked[k])
