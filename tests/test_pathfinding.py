from grid_env.grid import Grid, Terrain
from grid_env.pathfinding import dijkstra, find_path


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
