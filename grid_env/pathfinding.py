"""Layer 2 (pathfinding): OA- and difficult-terrain-aware routing.

The LLM only picks a tactical *intent*; the planner resolves it to a concrete
path. So the path quality is on us, not the model: if pathfinding ignored
opportunity attacks the spatial abstraction would leak (the model couldn't fix a
bad route). Edge costs therefore encode both double-cost difficult terrain and a
penalty for provoking an opportunity attack, while the returned ``provokers``
list reports the true distinct set of enemies that would get a reaction.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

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


def _footprint_cells(anchor: Cell, footprint: int) -> list[Cell]:
    ax, ay = anchor
    return [(ax + dx, ay + dy) for dx in range(footprint) for dy in range(footprint)]


def _anchor_valid(grid: Grid, anchor: Cell, footprint: int, blocked: set[Cell]) -> bool:
    return all(grid.passable(c) and c not in blocked for c in _footprint_cells(anchor, footprint))


def _entry_cost(grid: Grid, anchor: Cell, footprint: int) -> int:
    """Feet to enter a square: doubled if any newly-occupied cell is difficult."""
    difficult = any(grid.difficult(c) for c in _footprint_cells(anchor, footprint))
    return FEET_PER_SQUARE * (2 if difficult else 1)


def _threatened_by(anchor: Cell, footprint: int, threat: set[Cell]) -> bool:
    return any(c in threat for c in _footprint_cells(anchor, footprint))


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
    # priority by penalized cost (OA-aware routing); track true movement cost
    # separately so the budget is spent only on actual feet moved.
    pq: list[tuple[int, int, Cell]] = [(0, 0, start)]
    best_pen: dict[Cell, int] = {start: 0}
    real_cost: dict[Cell, int] = {start: 0}
    came_from: dict[Cell, Cell] = {}

    while pq:
        pen, rc, cell = heapq.heappop(pq)
        if pen > best_pen.get(cell, float("inf")):
            continue
        for dx, dy in _DIRS:
            nxt = (cell[0] + dx, cell[1] + dy)
            if not _anchor_valid(grid, nxt, footprint, blocked):
                continue
            move_cost = _entry_cost(grid, nxt, footprint)
            nxt_real = rc + move_cost
            if nxt_real > budget:
                continue
            provoke_pen = 0
            for threat in threat_zones.values():
                if _threatened_by(cell, footprint, threat) and not _threatened_by(nxt, footprint, threat):
                    provoke_pen += OA_PENALTY
            new_pen = pen + move_cost + provoke_pen
            if new_pen < best_pen.get(nxt, float("inf")):
                best_pen[nxt] = new_pen
                real_cost[nxt] = nxt_real
                came_from[nxt] = cell
                heapq.heappush(pq, (new_pen, nxt_real, nxt))

    results: dict[Cell, PathResult] = {}
    for cell, cost in real_cost.items():
        if cell == start:
            continue
        path = _reconstruct(came_from, start, cell)
        results[cell] = PathResult(cells=path, cost=cost, provokers=_provokers(path, footprint, threat_zones))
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


def _provokers(path: list[Cell], footprint: int, threat_zones: dict[str, set[Cell]]) -> list[str]:
    """Distinct enemies whose reach the mover leaves at some step (each gets one
    opportunity attack at most)."""
    provoked: set[str] = set()
    for cid, threat in threat_zones.items():
        for i in range(1, len(path)):
            if _threatened_by(path[i - 1], footprint, threat) and not _threatened_by(path[i], footprint, threat):
                provoked.add(cid)
                break
    return sorted(provoked)
