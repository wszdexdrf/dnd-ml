import random

from conftest import breath_cone, monster_json, ranged_attack

from grid_env.actions import enemy_threat_zones, legal_intents
from grid_env.combatant import Combatant
from grid_env.game import MarkovGame
from grid_env.grid import Grid, Terrain


def _game(combatants, w=20, h=20):
    return MarkovGame(Grid(w, h), combatants, rng=random.Random(0))


def test_legal_intents_include_attack_and_movement():
    a = Combatant.from_monster_json(monster_json(), "a", "mon", (5, 5))
    b = Combatant.from_monster_json(monster_json(), "b", "pc", (10, 5))
    g = _game([a, b])
    intents = legal_intents(g, a)
    kinds = {it.kind for it in intents}
    assert "attack" in kinds
    assert "move" in kinds or "pass" in kinds
    # the attack bundle folds in the enabling movement
    atk = next(it for it in intents if it.kind == "attack")
    assert atk.target_id == "b"
    assert atk.destination is not None


def test_incapacitated_actor_has_no_intents():
    a = Combatant.from_monster_json(monster_json(), "a", "mon", (5, 5))
    b = Combatant.from_monster_json(monster_json(), "b", "pc", (6, 5))
    g = _game([a, b])
    a.apply_condition("stunned")
    assert legal_intents(g, a) == []


def test_area_intent_catches_multiple_targets():
    a = Combatant.from_monster_json(
        monster_json(name="Dragon", size="L", actions=[breath_cone(size=30)]), "a", "mon", (5, 5)
    )
    b = Combatant.from_monster_json(monster_json(), "b", "pc", (5, 7))
    c = Combatant.from_monster_json(monster_json(), "c", "pc", (6, 8))
    g = _game([a, b, c])
    intents = legal_intents(g, a)
    area = [it for it in intents if it.kind == "area"]
    assert area
    assert any(len(it.target_ids) >= 2 for it in area)


def test_ranged_attack_excluded_under_total_cover():
    a = Combatant.from_monster_json(monster_json(actions=[ranged_attack()]), "a", "mon", (0, 5))
    b = Combatant.from_monster_json(monster_json(), "b", "pc", (10, 5))
    g = _game([a, b])
    # wall completely between them -> no LoS -> total cover -> no ranged attack
    for y in range(0, 11):
        g.grid.set_terrain((5, y), Terrain.WALL)
    intents = legal_intents(g, a)
    assert not any(it.kind == "attack" for it in intents)


def test_threat_zone_only_for_reacting_meleers():
    a = Combatant.from_monster_json(monster_json(), "a", "mon", (5, 5))
    b = Combatant.from_monster_json(monster_json(), "b", "pc", (6, 5))
    g = _game([a, b])
    zones = enemy_threat_zones(g, a)
    assert "b" in zones
    b.reaction_used = True
    assert "b" not in enemy_threat_zones(g, a)
