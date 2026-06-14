import random

import pytest
from conftest import melee_attack, monster_json

from grid_env.combatant import Combatant
from grid_env.env import CombatEnv
from grid_env.game import MarkovGame
from grid_env.grid import Grid
from grid_env.opponents import T0_RANDOM, T1_GREEDY, UtilityPolicy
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
