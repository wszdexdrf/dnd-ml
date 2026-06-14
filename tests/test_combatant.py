from conftest import melee_attack, monster_json

from grid_env.combatant import Combatant


def test_footprint_by_size():
    m = Combatant.from_monster_json(monster_json(size="M"), "a", "x", (0, 0))
    h = Combatant.from_monster_json(monster_json(size="H"), "b", "x", (0, 0))
    assert m.footprint == 1
    assert h.footprint == 3
    assert len(h.occupied_cells((2, 2))) == 9
    assert (4, 4) in h.occupied_cells((2, 2))


def test_ability_modifiers():
    m = Combatant.from_monster_json(monster_json(stats={"str": 20, "dex": 7, "con": 14, "int": 10, "wis": 10, "cha": 10}), "a", "x", (0, 0))
    assert m.mod("str") == 5
    assert m.mod("dex") == -2
    assert m.mod("con") == 2


def test_damage_resist_immune_vuln():
    m = Combatant.from_monster_json(monster_json(immune=["fire"]), "a", "x", (0, 0))
    m.damage_resist = {"cold"}
    m.damage_vuln = {"thunder"}
    assert m.damage_multiplier("fire") == 0.0
    assert m.damage_multiplier("cold") == 0.5
    assert m.damage_multiplier("thunder") == 2.0
    assert m.damage_multiplier("force") == 1.0


def test_apply_damage_with_temp_hp_and_resist():
    m = Combatant.from_monster_json(monster_json(hp=30, immune=["fire"]), "a", "x", (0, 0))
    m.damage_resist = {"cold"}
    m.temp_hp = 5
    dealt = m.apply_damage(20, "cold")  # halved to 10, 5 absorbed by temp -> 5 to hp
    assert dealt == 5
    assert m.current_hp == 25
    assert m.temp_hp == 0
    assert m.apply_damage(100, "fire") == 0  # immune


def test_condition_immunity():
    m = Combatant.from_monster_json(monster_json(cond_immune=["frightened"]), "a", "x", (0, 0))
    assert not m.apply_condition("frightened")
    assert m.apply_condition("poisoned")
    assert m.has_condition("poisoned")


def test_serialization_roundtrip_preserves_state():
    m = Combatant.from_monster_json(monster_json(actions=[melee_attack()]), "a", "x", (3, 4))
    m.current_hp = 12
    m.apply_condition("prone")
    m.reaction_used = True
    m2 = Combatant.from_dict(m.to_dict())
    assert m2.cid == "a"
    assert m2.position == (3, 4)
    assert m2.current_hp == 12
    assert m2.has_condition("prone")
    assert m2.reaction_used
    assert m2.statblock.actions[0].to_hit == m.statblock.actions[0].to_hit
