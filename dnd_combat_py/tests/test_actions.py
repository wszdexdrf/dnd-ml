import random

from conftest import breath_cone, emanation_save, monster_json, ranged_attack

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


def test_emanation_only_catches_adjacent_creatures():
    """A self-centered emanation ("within 10 feet") must catch only creatures the
    actor's body can reach, not a chosen target anywhere on the map. ``far`` sits
    beyond even move-then-emanate range (speed + footprint + radius), so it is
    never engulfed."""
    a = Combatant.from_monster_json(
        monster_json(name="Drake", size="H", actions=[emanation_save(radius=10)]), "a", "mon", (10, 10)
    )
    near = Combatant.from_monster_json(monster_json(), "near", "pc", (13, 11))   # touching the H body
    far = Combatant.from_monster_json(monster_json(), "far", "pc", (28, 28))     # unreachable this turn
    g = _game([a, near, far], w=30, h=30)
    area = [it for it in legal_intents(g, a) if it.kind == "area"]
    assert area, "emanation should be offered"
    caught = set().union(*(set(it.target_ids) for it in area))
    assert "near" in caught and "far" not in caught


def test_emanation_los_is_footprint_aware():
    """A Huge body adjacent to a target is not occluded just because a wall sits on
    the line from its anchor corner."""
    a = Combatant.from_monster_json(
        monster_json(name="Drake", size="H", actions=[emanation_save(radius=10)]), "a", "mon", (15, 13)
    )
    k1 = Combatant.from_monster_json(monster_json(), "k1", "pc", (15, 16))
    k2 = Combatant.from_monster_json(monster_json(), "k2", "pc", (14, 16))
    g = _game([a, k1, k2], w=30, h=30)
    g.grid.set_terrain((14, 15), Terrain.WALL)  # blocks anchor (15,13)->k2, not body (15,15)->k2
    area = [it for it in legal_intents(g, a) if it.kind == "area"]
    assert any(set(it.target_ids) == {"k1", "k2"} for it in area)


def test_area_intents_fold_in_repositioning():
    """The agent can step into a cone that catches more enemies, not only fire from
    where it stands."""
    a = Combatant.from_monster_json(
        monster_json(name="Drake", actions=[breath_cone(size=30)]), "a", "mon", (15, 15)
    )
    # enemies on opposite sides: no single cone from (15,15) catches both (they are
    # ~180 deg apart), but stepping off the line between them lets one cone do it.
    e1 = Combatant.from_monster_json(monster_json(), "e1", "pc", (14, 15))
    e2 = Combatant.from_monster_json(monster_json(), "e2", "pc", (16, 15))
    g = _game([a, e1, e2], w=30, h=30)
    area = [it for it in legal_intents(g, a) if it.kind == "area"]
    # the both-enemies option only exists by repositioning (move cost > 0)
    both = [it for it in area if set(it.target_ids) == {"e1", "e2"}]
    assert both and all(it.move_cost > 0 for it in both)


def test_movement_offers_approach_per_enemy():
    a = Combatant.from_monster_json(monster_json(), "a", "mon", (15, 15))
    e1 = Combatant.from_monster_json(monster_json(), "e1", "pc", (15, 5))
    e2 = Combatant.from_monster_json(monster_json(), "e2", "pc", (5, 15))
    g = _game([a, e1, e2], w=30, h=30)
    approaches = [it for it in legal_intents(g, a) if it.label.startswith("Approach")]
    # distinct destinations toward each separated enemy
    assert len({it.destination for it in approaches}) >= 2


def test_threat_zone_only_for_reacting_meleers():
    a = Combatant.from_monster_json(monster_json(), "a", "mon", (5, 5))
    b = Combatant.from_monster_json(monster_json(), "b", "pc", (6, 5))
    g = _game([a, b])
    zones = enemy_threat_zones(g, a)
    assert "b" in zones
    b.reaction_used = True
    assert "b" not in enemy_threat_zones(g, a)
