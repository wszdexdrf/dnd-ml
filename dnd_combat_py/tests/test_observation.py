import random

from conftest import monster_json

from grid_env.combatant import Combatant
from grid_env.game import MarkovGame
from grid_env.grid import Grid, Terrain
from grid_env.observation import hp_band, render_observation


def test_hp_band_thresholds():
    assert hp_band(0, 10) == "down"
    assert hp_band(10, 10) == "healthy"
    assert hp_band(6, 10) == "hurt"
    assert hp_band(4, 10) == "bloodied"
    assert hp_band(1, 10) == "critical"


def test_render_contains_expected_tags():
    a = Combatant.from_monster_json(monster_json(name="Brute"), "a", "mon", (5, 5))
    b = Combatant.from_monster_json(monster_json(name="Knight"), "b", "pc", (8, 5))
    g = MarkovGame(Grid(20, 20), [a, b], rng=random.Random(0))
    g.grid.set_terrain((6, 5), Terrain.OBSTACLE)
    actor, legendary = g.current_decider()
    obs = render_observation(g, actor, g.legal_intents(), legendary)
    for tag in ("<observation>", "<self ", "<combatants>", "<terrain", "<legal_actions", "<task>"):
        assert tag in obs
    # enemy shown with an HP band rather than exact HP
    assert 'hp_band="healthy"' in obs
    # legal actions are enumerated with integer ids
    assert 'id="0"' in obs
