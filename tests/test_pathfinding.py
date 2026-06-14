import heapq
import random

from grid_env.grid import FEET_PER_SQUARE, Grid, Terrain
from grid_env.pathfinding import OA_PENALTY, dijkstra, find_path

_DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _reference_dijkstra(g, start, F, blocked, tz, budget):
    """The pre-vectorization scalar Dijkstra, kept as a parity oracle. Returns
    {cell: (cost, tuple(provokers))}."""
    def fp(a):
        return [(a[0] + dx, a[1] + dy) for dx in range(F) for dy in range(F)]

    def valid(a):
        return all(g.passable(c) and c not in blocked for c in fp(a))

    def ecost(a):
        return FEET_PER_SQUARE * (2 if any(g.difficult(c) for c in fp(a)) else 1)

    def thr(a, t):
        return any(c in t for c in fp(a))

    pq = [(0, 0, start)]
    bp = {start: 0}
    rc = {start: 0}
    cf = {}
    while pq:
        pen, real, cell = heapq.heappop(pq)
        if pen > bp.get(cell, float("inf")):
            continue
        for dx, dy in _DIRS:
            nxt = (cell[0] + dx, cell[1] + dy)
            if not valid(nxt):
                continue
            mc = ecost(nxt)
            nr = real + mc
            if nr > budget:
                continue
            pp = sum(OA_PENALTY for t in tz.values() if thr(cell, t) and not thr(nxt, t))
            npen = pen + mc + pp
            if npen < bp.get(nxt, float("inf")):
                bp[nxt], rc[nxt], cf[nxt] = npen, nr, cell
                heapq.heappush(pq, (npen, nr, nxt))

    out = {}
    for cell, cost in rc.items():
        if cell == start:
            continue
        path = [cell]
        while path[-1] != start:
            path.append(cf[path[-1]])
        path.reverse()
        provoked = sorted(
            cid for cid, t in tz.items()
            if any(thr(path[i - 1], t) and not thr(path[i], t) for i in range(1, len(path)))
        )
        out[cell] = (cost, tuple(provoked))
    return out


def test_vectorized_dijkstra_matches_scalar_reference():
    """Vectorized field precompute must not change the graph search: reachable set,
    costs, and provokers must equal the scalar reference on random scenarios."""
    rng = random.Random(1)
    for _ in range(120):
        w, h = rng.randint(8, 22), rng.randint(8, 22)
        g = Grid(w, h)
        for _ in range(rng.randint(0, 18)):
            g.set_terrain((rng.randrange(w), rng.randrange(h)),
                          rng.choice([Terrain.WALL, Terrain.OBSTACLE, Terrain.DIFFICULT, Terrain.HAZARD]))
        F = rng.choice([1, 1, 1, 2, 3])
        start = (rng.randint(0, w - F), rng.randint(0, h - F))
        if not all(g.passable(c) for c in [(start[0] + dx, start[1] + dy) for dx in range(F) for dy in range(F)]):
            continue
        blocked = {(rng.randrange(w), rng.randrange(h)) for _ in range(rng.randint(0, 6))}
        blocked -= {(start[0] + dx, start[1] + dy) for dx in range(F) for dy in range(F)}
        tz = {}
        for k in range(rng.randint(0, 3)):
            ex, ey, r = rng.randrange(w), rng.randrange(h), rng.choice([1, 2])
            tz[f"e{k}"] = {(ex + dx, ey + dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)}
        budget = rng.choice([10, 20, 30, 45, 60])

        ref = _reference_dijkstra(g, start, F, blocked, tz, budget)
        got = {c: (pr.cost, tuple(pr.provokers)) for c, pr in dijkstra(g, start, F, blocked, tz, budget).items()}
        assert got == ref


def test_straight_path_cost():
    g = Grid(20, 20)
    res = find_path(g, (0, 0), (3, 0), footprint=1, blocked=set(), threat_zones={}, budget=30)
    assert res is not None
    assert res.cost == 15  # 3 squares * 5 ft
    assert res.provokers == []


def test_difficult_terrain_doubles_cost():
    g = Grid(20, 20)
    g.set_terrain((1, 0), Terrain.DIFFICULT)
    # entering a single difficult square costs 10 ft (double); the corner forces
    # the direct entry rather than a cheaper detour.
    res = find_path(g, (0, 0), (1, 0), footprint=1, blocked=set(), threat_zones={}, budget=10)
    assert res.cost == 10


def test_difficult_terrain_band_is_costlier_than_open():
    open_grid = Grid(20, 20)
    diff_grid = Grid(20, 20)
    for y in range(20):  # full-height difficult band forces movement through it
        diff_grid.set_terrain((3, y), Terrain.DIFFICULT)
    open_path = find_path(open_grid, (0, 0), (6, 0), 1, set(), {}, budget=200)
    diff_path = find_path(diff_grid, (0, 0), (6, 0), 1, set(), {}, budget=200)
    assert diff_path.cost > open_path.cost


def test_wall_blocks_and_reroutes():
    g = Grid(20, 20)
    for y in range(0, 19):
        g.set_terrain((5, y), Terrain.WALL)  # wall with a gap at y=19
    res = find_path(g, (0, 0), (10, 0), footprint=1, blocked=set(), threat_zones={}, budget=500)
    assert res is not None
    assert all(g.passable(c) for c in res.cells)


def test_budget_limits_reach():
    g = Grid(20, 20)
    reachable = dijkstra(g, (0, 0), footprint=1, blocked=set(), threat_zones={}, budget=10)
    assert (2, 0) in reachable  # 10 ft = 2 squares
    assert (5, 0) not in reachable


def test_oa_aware_routing_avoids_threat_when_possible():
    g = Grid(20, 20)
    # enemy threatens a column; a detour avoids leaving its reach
    threat = {"enemy": {(3, y) for y in range(20)}}
    # going from (2,0) to (2,5) stays out of threat entirely -> no provoke
    res = find_path(g, (2, 0), (2, 5), footprint=1, blocked=set(), threat_zones=threat, budget=60)
    assert res.provokers == []


def test_oa_reported_when_leaving_reach():
    g = Grid(20, 20)
    threat = {"enemy": {(0, 0), (1, 0), (0, 1), (1, 1)}}
    res = find_path(g, (0, 0), (5, 0), footprint=1, blocked=set(), threat_zones=threat, budget=60)
    assert "enemy" in res.provokers
