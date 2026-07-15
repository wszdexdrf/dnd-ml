import random

from conftest import melee_attack, monster_json, ranged_attack, save_attack

from grid_env.combatant import Combatant
from grid_env.compiler import compile_action
from grid_env.game import MarkovGame
from grid_env.grid import Grid, Terrain
from grid_env.resolver import gather_attack_modifiers, resolve_attack, resolve_save


class ScriptedRNG:
    """Deterministic randint source for forcing specific rolls."""

    def __init__(self, values):
        self.values = list(values)
        self.i = 0

    def randint(self, a, b):
        v = self.values[self.i % len(self.values)]
        self.i += 1
        return min(max(v, a), b)

    def random(self):
        return 0.5


def _duel(pos_a=(5, 5), pos_b=(5, 6), a_kwargs=None, b_kwargs=None):
    a = Combatant.from_monster_json(monster_json(**(a_kwargs or {})), "a", "mon", pos_a)
    b = Combatant.from_monster_json(monster_json(**(b_kwargs or {})), "b", "pc", pos_b)
    g = MarkovGame(Grid(20, 20), [a, b], rng=random.Random(0))
    return g, a, b


def test_attack_hits_and_deals_damage():
    g, a, b = _duel(b_kwargs={"ac": 10})
    g.rng = ScriptedRNG([15, 4, 4])  # to-hit roll then damage dice
    action = compile_action(melee_attack(hit=5, dmg="2d6 + 3"))
    hp_before = b.current_hp
    out = resolve_attack(g.rng, g, a, b, action)
    assert out.landed
    assert out.damage > 0
    assert b.current_hp == hp_before - out.damage


def test_nat_1_always_misses():
    g, a, b = _duel(b_kwargs={"ac": 1})
    g.rng = ScriptedRNG([1])
    out = resolve_attack(g.rng, g, a, b, compile_action(melee_attack()))
    assert not out.landed


def test_nat_20_crits():
    g, a, b = _duel(b_kwargs={"ac": 99})
    g.rng = ScriptedRNG([20, 3, 3, 3, 3])
    out = resolve_attack(g.rng, g, a, b, compile_action(melee_attack(dmg="2d6 + 3")))
    assert out.landed and out.crit


def test_failed_save_applies_condition_and_damage():
    g, a, b = _duel()
    g.rng = ScriptedRNG([1, 3, 3, 3])  # low save roll
    action = compile_action(save_attack(dc=25, condition="poisoned", half=True))
    out = resolve_save(g.rng, g, a, b, action)
    assert out.landed
    assert out.condition_applied == "poisoned"
    assert b.has_condition("poisoned")
    assert out.damage > 0


def test_successful_save_half_damage():
    g, a, b = _duel()
    g.rng = ScriptedRNG([20, 3, 3, 3])  # high save roll -> success
    action = compile_action(save_attack(dc=2, dmg="4d6", condition="poisoned", half=True))
    out = resolve_save(g.rng, g, a, b, action)
    assert not out.landed
    assert out.condition_applied is None
    assert out.damage > 0  # half damage on success


def test_legendary_resistance_negates_failed_save():
    g, a, b = _duel(b_kwargs={"legendary": [melee_attack()],
                              "traits": [{"name": "Legendary Resistance (1/Day)", "entries": ["x"]}]})
    assert b.legendary_resist_left == 1
    g.rng = ScriptedRNG([1])  # would fail
    action = compile_action(save_attack(dc=25, condition="stunned", half=False))
    out = resolve_save(g.rng, g, a, b, action)
    assert out.used_legendary_resistance
    assert not out.landed
    assert not b.has_condition("stunned")
    assert b.legendary_resist_left == 0


def test_concentration_breaks_on_damage():
    g, a, b = _duel(b_kwargs={"ac": 1})
    b.concentrating_on = "Hold Person"
    g.rng = ScriptedRNG([15, 6, 6, 1])  # hit, big damage, then low con save
    out = resolve_attack(g.rng, g, a, b, compile_action(melee_attack(dmg="2d6 + 3")))
    assert out.concentration_broken == "Hold Person"
    assert b.concentrating_on is None


def test_cover_adds_to_ac():
    g, a, b = _duel(pos_a=(0, 5), pos_b=(9, 5))
    g.grid.set_terrain((5, 5), Terrain.OBSTACLE)
    _, _, sources, cover_bonus = gather_attack_modifiers(g, a, b, compile_action(ranged_attack()))
    assert cover_bonus > 0
    assert any("cover" in s for s in sources)


def test_prone_target_within_5ft_grants_advantage():
    g, a, b = _duel(pos_a=(5, 5), pos_b=(5, 6))
    b.apply_condition("prone")
    adv, disadv, sources, _ = gather_attack_modifiers(g, a, b, compile_action(melee_attack()))
    assert adv and not disadv
