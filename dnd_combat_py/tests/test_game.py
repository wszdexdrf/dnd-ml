import random

from conftest import melee_attack, monster_json

from grid_env.combatant import Combatant
from grid_env.game import MarkovGame
from grid_env.grid import Grid


def _make(seed=0):
    a = Combatant.from_monster_json(monster_json(name="A", hp=20), "a", "mon", (5, 5))
    b = Combatant.from_monster_json(monster_json(name="B", hp=20), "b", "pc", (6, 5))
    return MarkovGame(Grid(20, 20), [a, b], rng=random.Random(seed))


def test_initiative_deterministic_with_seed():
    assert _make(0).initiative == _make(0).initiative


def test_full_episode_terminates_with_winner():
    g = _make(1)
    guard = 0
    while not g.is_over and guard < 500:
        actor, _ = g.current_decider()
        intents = g.legal_intents()
        g.step(intents[0] if intents else None)
        guard += 1
    assert g.is_over
    assert g.winner_faction in {"mon", "pc"}
    assert len(g.factions_alive()) == 1


def test_step_info_reports_raw_quantities():
    g = _make(2)
    # find a turn where the current actor can attack
    info = None
    for _ in range(20):
        actor, _ = g.current_decider()
        intents = g.legal_intents()
        attack = next((it for it in intents if it.kind == "attack"), None)
        info = g.step(attack or (intents[0] if intents else None))
        if attack is not None:
            break
    assert info is not None
    assert info.actor in {"a", "b"}
    assert info.round >= 1
    # raw fields exist for the reward function to consume
    for field in ("damage_dealt", "damage_taken", "resources_spent", "conditions_inflicted", "kills"):
        assert hasattr(info, field)


def test_resource_consumption_recorded():
    j = monster_json(name="Caster", actions=[{
        "name": "Fireball (3/Day)",
        "entries": ["DC {@dc 15} Dexterity save, {@damage 8d6}) fire damage."],
    }])
    a = Combatant.from_monster_json(j, "a", "mon", (5, 5))
    b = Combatant.from_monster_json(monster_json(), "b", "pc", (5, 6))
    g = MarkovGame(Grid(20, 20), [a, b], rng=random.Random(3))
    # ensure it's the caster's turn
    while g.current_decider()[0].cid != "a":
        intents = g.legal_intents()
        g.step(intents[0] if intents else None)
        if g.is_over:
            return
    before = a.action_uses.get("Fireball", None)
    intents = g.legal_intents()
    area = next((it for it in intents if it.kind == "area"), None)
    if area:
        info = g.step(area)
        assert info.resources_spent >= 1
        assert a.action_uses["Fireball"] == before - 1


def test_legendary_window_opens_after_a_turn():
    boss = Combatant.from_monster_json(
        monster_json(name="Boss", hp=80, legendary=[melee_attack(name="Tail")]), "boss", "mon", (5, 5)
    )
    pc = Combatant.from_monster_json(monster_json(name="PC", hp=80), "pc", "pc", (6, 5))
    g = MarkovGame(Grid(20, 20), [boss, pc], rng=random.Random(0))
    saw_legendary = False
    for _ in range(12):
        actor, legendary = g.current_decider()
        if legendary:
            saw_legendary = True
            break
        intents = g.legal_intents()
        g.step(intents[0] if intents else None)
        if g.is_over:
            break
    assert saw_legendary


def test_no_legendary_window_after_own_turn():
    """A legendary creature must not get a legendary window immediately after its
    own turn -- only at the end of *other* creatures' turns."""
    boss = Combatant.from_monster_json(
        monster_json(name="Boss", hp=200, legendary=[melee_attack(name="Tail")]), "boss", "mon", (5, 5)
    )
    p1 = Combatant.from_monster_json(monster_json(name="P1", hp=200), "p1", "pc", (6, 5))
    p2 = Combatant.from_monster_json(monster_json(name="P2", hp=200), "p2", "pc", (5, 6))
    g = MarkovGame(Grid(20, 20), [boss, p1, p2], rng=random.Random(3))

    prev = None
    for _ in range(60):
        actor, legendary = g.current_decider()
        # never a boss legendary window directly after the boss's own main turn
        assert not (prev == ("boss", False) and (actor.cid, legendary) == ("boss", True))
        prev = (actor.cid, legendary)
        intents = g.legal_intents()
        g.step(intents[0] if intents else None)
        if g.is_over:
            break


def test_legendary_budget_not_refreshed_mid_round():
    """The boss may spend its legendary budget at most once per round-worth of
    other creatures' turns; it must not silently refresh between those windows."""
    boss = Combatant.from_monster_json(
        monster_json(name="Boss", hp=400, legendary=[melee_attack(name="Tail")]), "boss", "mon", (5, 5)
    )
    pcs = [Combatant.from_monster_json(monster_json(name=f"P{i}", hp=400), f"p{i}", "pc", (6 + i, 5))
           for i in range(3)]
    g = MarkovGame(Grid(40, 40), [boss, *pcs], rng=random.Random(1))

    # Tail costs 1 LA, budget is 3 -> at most 3 legendary attacks between two of the
    # boss's own turns. Drive everyone to always take their first legal action.
    legendary_attacks = 0
    start_round = g.round_number
    guard = 0
    while not g.is_over and g.round_number < start_round + 1 and guard < 200:
        guard += 1
        actor, legendary = g.current_decider()
        intents = g.legal_intents()
        info = g.step(intents[0] if intents else None)
        if info.legendary and info.outcomes:
            legendary_attacks += 1
    assert legendary_attacks <= 3
