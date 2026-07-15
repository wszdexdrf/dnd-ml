import random

import pytest
from conftest import breath_cone, melee_attack, monster_json, save_attack

from grid_env.actions import Intent, legal_intents
from grid_env.combatant import Combatant
from grid_env.compiler import compile_action
from grid_env.env import CombatEnv
from grid_env.game import MarkovGame
from grid_env.grid import Grid
from grid_env.opponents import (
    T0_RANDOM,
    T1_GREEDY,
    T3_WEAKNESS,
    T4_RESOURCE,
    UtilityPolicy,
)
from grid_env.scenario import Scenario, generate_scenario


def _scenario():
    a = Combatant.from_monster_json(monster_json(name="Brute", hp=40), "a", "mon", (5, 5))
    b = Combatant.from_monster_json(monster_json(name="Knight", hp=30), "b", "party", (8, 5))
    return Scenario(grid=Grid(20, 20), combatants=[a, b])


def test_scenario_serialization_roundtrip():
    scn = _scenario()
    scn2 = Scenario.from_dict(scn.to_dict())
    assert len(scn2.combatants) == 2
    assert scn2.combatants[0].position == (5, 5)


def test_scenario_make_game_is_independent():
    scn = _scenario()
    g1 = scn.make_game(random.Random(0))
    g1.combatants[0].current_hp = 1
    g2 = scn.make_game(random.Random(0))
    assert g2.combatants[0].current_hp == g2.combatants[0].max_hp  # not mutated


def test_env_manual_reset_and_step():
    env = CombatEnv(_scenario(), rng=random.Random(0))
    obs = env.reset()
    assert "<observation>" in obs
    intents = env.legal_actions()
    assert intents
    obs2, reward, done, info = env.step(0)
    assert reward == 0.0  # engine is reward-agnostic
    assert "step" in info


def test_env_out_of_range_action_raises():
    env = CombatEnv(_scenario(), rng=random.Random(0))
    env.reset()
    with pytest.raises(IndexError):
        env.step(999)


def test_env_single_agent_autoplays_opponent():
    env = CombatEnv(_scenario(), agent_faction="mon",
                    opponent=UtilityPolicy(tier=T1_GREEDY, tau=0.0, rng=random.Random(0)),
                    rng=random.Random(0))
    env.reset()
    # every decision presented to the caller belongs to the agent faction
    for _ in range(50):
        actor, _ = env.current
        assert actor.faction == "mon"
        intents = env.legal_actions()
        obs, r, done, info = env.step(0 if intents else None)
        if done:
            break


def test_opponent_t0_returns_valid_index():
    env = CombatEnv(_scenario(), rng=random.Random(0))
    env.reset()
    pol = UtilityPolicy(tier=T0_RANDOM, rng=random.Random(1))
    idx = pol.choose(env.game, env.current[0], env.legal_actions())
    assert 0 <= idx < len(env.legal_actions())


def test_opponent_argmax_prefers_higher_value_attack():
    # weak vs strong attack against the same target; argmax (tau=0) should pick strong
    a = Combatant.from_monster_json(
        monster_json(name="A", actions=[melee_attack(name="Weak", hit=5, dmg="1d4"),
                                        melee_attack(name="Strong", hit=5, dmg="4d12 + 8")]),
        "a", "mon", (5, 5),
    )
    b = Combatant.from_monster_json(monster_json(name="B"), "b", "party", (6, 5))
    g = MarkovGame(Grid(20, 20), [a, b], rng=random.Random(0))
    pol = UtilityPolicy(tier=T1_GREEDY, tau=0.0, rng=random.Random(0))
    from grid_env.actions import legal_intents
    intents = legal_intents(g, a)  # intents for a specifically
    idx = pol.choose(g, a, intents)
    assert "Strong" in intents[idx].label


# -- T3: exploit weaknesses -------------------------------------------------


def test_t3_avoids_resisted_damage_type_but_t1_does_not():
    # equal to-hit; raw damage favors the fire attack, but the target resists fire.
    a = Combatant.from_monster_json(
        monster_json(name="A", actions=[melee_attack(name="Fire", dmg="2d6", dtype="fire"),
                                        melee_attack(name="Slash", dmg="1d10", dtype="slashing")]),
        "a", "mon", (5, 5),
    )
    b = Combatant.from_monster_json(monster_json(name="B"), "b", "party", (6, 5))
    b.damage_resist = {"fire"}
    g = MarkovGame(Grid(20, 20), [a, b], rng=random.Random(0))
    intents = legal_intents(g, a)

    t1 = UtilityPolicy(tier=T1_GREEDY, tau=0.0).choose(g, a, intents)
    t3 = UtilityPolicy(tier=T3_WEAKNESS, tau=0.0).choose(g, a, intents)
    assert "Fire" in intents[t1].label    # raw-damage greedy walks into the resistance
    assert "Slash" in intents[t3].label   # weakness-aware swaps to the unresisted type


def test_t3_does_not_value_condition_against_immune_target():
    comp = compile_action(save_attack(condition="poisoned", dmg="3d6", dtype="poison"))
    actor = Combatant.from_monster_json(monster_json(name="A"), "a", "mon", (5, 5))
    normal = Combatant.from_monster_json(monster_json(name="N"), "n", "party", (6, 5))
    immune = Combatant.from_monster_json(monster_json(name="I"), "i", "party", (7, 5))
    immune.condition_immunities = ["poisoned"]

    t3 = UtilityPolicy(tier=T3_WEAKNESS)
    assert t3._attack_value(actor, normal, comp) > t3._attack_value(actor, immune, comp)
    # the naive tier values the (wasted) condition equally on both targets
    t1 = UtilityPolicy(tier=T1_GREEDY)
    assert t1._attack_value(actor, normal, comp) == t1._attack_value(actor, immune, comp)


def test_t3_reads_dump_stat_saves():
    comp = compile_action(save_attack(dc=15, ability="Dexterity", dmg="6d6"))
    low = {"str": 10, "dex": 8, "con": 10, "int": 10, "wis": 10, "cha": 10}
    high = {"str": 10, "dex": 20, "con": 10, "int": 10, "wis": 10, "cha": 10}
    clumsy = Combatant.from_monster_json(monster_json(name="Clumsy", stats=low), "c", "party", (6, 5))
    nimble = Combatant.from_monster_json(monster_json(name="Nimble", stats=high), "d", "party", (7, 5))

    t3 = UtilityPolicy(tier=T3_WEAKNESS)
    assert t3._save_fail_prob(clumsy, comp) > t3._save_fail_prob(nimble, comp)
    # naive tier treats every save as a coin flip, blind to the dump stat
    t1 = UtilityPolicy(tier=T1_GREEDY)
    assert t1._save_fail_prob(clumsy, comp) == t1._save_fail_prob(nimble, comp) == 0.5


# -- T4: resource economy ---------------------------------------------------


def test_t4_banks_limited_aoe_for_more_targets():
    breath = compile_action(breath_cone())  # cone + recharge => a limited area action
    one = Intent(kind="area", label="Fire Breath", action=breath, target_ids=["x"])
    two = Intent(kind="area", label="Fire Breath", action=breath, target_ids=["x", "y"])

    t4 = UtilityPolicy(tier=T4_RESOURCE)
    assert t4._resource_factor(one) < t4._resource_factor(two) == 1.0
    # below T4 the policy fires its breath weapon the moment it is available
    assert UtilityPolicy(tier=T3_WEAKNESS)._resource_factor(one) == 1.0


def test_t4_does_not_damp_at_will_areas():
    at_will = compile_action(save_attack(dmg="2d6"))  # no recharge / uses => not limited
    intent = Intent(kind="area", label="Spit", action=at_will, target_ids=["x"])
    assert UtilityPolicy(tier=T4_RESOURCE)._resource_factor(intent) == 1.0


def test_generate_scenario_validity(mm_monsters):
    rng = random.Random(11)
    boss = mm_monsters["Adult Red Dragon"]
    party = [mm_monsters["Knight"], mm_monsters["Acolyte"], mm_monsters["Scout"]]
    scn = generate_scenario(boss, party, rng)
    assert scn.grid.width >= 20 and scn.grid.height >= 20
    assert all(c.is_alive for c in scn.combatants)  # nobody starts dead
    # boss can reach at least one enemy region (grid is connected/open enough)
    g = scn.make_game(random.Random(0))
    assert not g.is_over
    scn2 = Scenario.from_dict(scn.to_dict())
    assert len(scn2.combatants) == len(scn.combatants)
