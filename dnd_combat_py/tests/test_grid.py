import random

import numpy as np

from grid_env.grid import Cover, Grid, Terrain, chebyshev


def test_vectorized_cover_matches_scalar_tracer():
    """The batched cover_from_anchors must agree, bucket-for-bucket, with the exact
    scalar Amanatides tracer (_compute_cover) on random terrain."""
    rng = random.Random(0)
    for _ in range(40):
        w, h = rng.randint(5, 24), rng.randint(5, 24)
        g = Grid(w, h)
        for _ in range(rng.randint(2, 24)):
            g.set_terrain((rng.randrange(w), rng.randrange(h)),
                          rng.choice([Terrain.WALL, Terrain.OBSTACLE]))
        anchors = [(rng.randrange(w), rng.randrange(h)) for _ in range(50)]
        target = (rng.randrange(w), rng.randrange(h))
        vec = g.cover_from_anchors(np.asarray(anchors), target)
        for i, a in enumerate(anchors):
            expected = Cover.NONE if a == target else g._compute_cover(a, target)
            assert int(vec[i]) == int(expected), (a, target, int(vec[i]), int(expected))


def test_chebyshev_feet():
    assert chebyshev((0, 0), (3, 0)) == 15
    assert chebyshev((0, 0), (3, 3)) == 15  # diagonal == orthogonal
    assert chebyshev((1, 1), (4, 5)) == 20


def test_in_bounds_and_passable():
    g = Grid(10, 10)
    assert g.in_bounds((0, 0))
    assert not g.in_bounds((10, 0))
    assert g.passable((5, 5))
    g.set_terrain((5, 5), Terrain.WALL)
    assert not g.passable((5, 5))


def test_difficult_terrain_flag():
    g = Grid(10, 10)
    g.set_terrain((2, 2), Terrain.DIFFICULT)
    assert g.difficult((2, 2))
    assert not g.difficult((3, 3))


def test_line_of_sight_blocked_by_wall():
    g = Grid(10, 10)
    assert g.has_line_of_sight((0, 0), (9, 0))
    g.set_terrain((5, 0), Terrain.WALL)
    assert not g.has_line_of_sight((0, 0), (9, 0))


def test_cover_from_obstacle():
    g = Grid(10, 10)
    assert g.cover_between((0, 5), (9, 5)) == Cover.NONE
    g.set_terrain((5, 5), Terrain.OBSTACLE)
    cover = g.cover_between((0, 5), (9, 5))
    assert cover in (Cover.HALF, Cover.THREE_QUARTERS)


def test_grid_serialization_roundtrip():
    g = Grid(12, 8)
    g.set_terrain((1, 1), Terrain.WALL)
    g.set_terrain((2, 3), Terrain.DIFFICULT)
    g.set_terrain((4, 4), Terrain.HAZARD)
    g2 = Grid.from_dict(g.to_dict())
    assert g2.width == 12 and g2.height == 8
    assert not g2.passable((1, 1))
    assert g2.difficult((2, 3))
    assert g2.hazard((4, 4))
