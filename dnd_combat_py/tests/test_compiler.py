from conftest import breath_cone, melee_attack, monster_json, ranged_attack, save_attack

from grid_env.compiler import Cost, Targeting, compile_action, compile_statblock


def test_melee_attack_parse():
    ca = compile_action(melee_attack(hit=7, dmg="2d10 + 4", dtype="slashing", reach=10))
    assert ca.is_attack and ca.is_melee
    assert ca.to_hit == 7
    assert ca.damage_formula == "2d10 + 4"
    assert ca.damage_type == "slashing"
    assert ca.reach == 10
    assert ca.parse_ok


def test_ranged_attack_parse():
    ca = compile_action(ranged_attack(rng="80/320"))
    assert ca.is_ranged and not ca.is_melee
    assert ca.range_normal == 80 and ca.range_long == 320
    assert ca.max_range == 320


def test_save_attack_parse():
    ca = compile_action(save_attack(dc=15, ability="Constitution", condition="poisoned"))
    assert ca.is_save and not ca.is_attack
    assert ca.save_dc == 15
    assert ca.save_ability == "con"
    assert ca.condition == "poisoned"
    assert ca.save_half
    assert ca.parse_ok


def test_recharge_area_parse():
    ca = compile_action(breath_cone(size=60))
    assert ca.targeting == Targeting.AREA
    assert ca.area_shape == "cone"
    assert ca.area_size == 60
    assert ca.recharge_min == 5
    assert ca.uses_period == "recharge"
    assert ca.max_uses is None  # recharge tracked separately, not as /day uses


def test_multiattack_flagged_not_parse_ok():
    ca = compile_action({"name": "Multiattack", "entries": ["The brute makes two slam attacks."]})
    assert ca.is_multiattack
    assert not ca.parse_ok


def test_multiattack_attacks_with_weapon_phrasing():
    # Goblin Boss phrasing: weapon named after "attacks with its ..."
    ca = compile_action({
        "name": "Multiattack",
        "entries": ["The goblin makes two attacks with its scimitar. "
                    "The second attack has disadvantage."],
    })
    assert ca.is_multiattack
    assert ca.multiattack_options == [["scimitar", "scimitar"]]


def test_multiattack_generic_melee_keeps_count():
    # No weapon named: keep the "melee" marker per attack so callers honour the count
    ca = compile_action({"name": "Multiattack", "entries": ["The knight makes two melee attacks."]})
    assert ca.multiattack_options == [["melee", "melee"]]


def test_multiattack_alternative_routines_split():
    # "or two maul attacks" is a separate routine; "or its longbow" is a weapon choice
    ca = compile_action({"name": "Multiattack",
                         "entries": ["The Dao makes two fist attacks or two maul attacks."]})
    assert ca.multiattack_options == [["fist", "fist"], ["maul", "maul"]]
    ca2 = compile_action({"name": "Multiattack",
                          "entries": ["The orc makes two attacks with its greataxe or its spear."]})
    assert ca2.multiattack_options == [["greataxe", "greataxe"]]


def test_conditional_clause_marks_not_parse_ok():
    ca = compile_action({
        "name": "Gaze",
        "entries": ["If a creature starts its turn within 30 ft. it must make a DC {@dc 13} "
                    "Constitution saving throw or be {@condition petrified}."],
    })
    assert not ca.parse_ok


def test_statblock_serialization_roundtrip():
    j = monster_json(
        actions=[{"name": "Multiattack", "entries": ["makes two slams"]}, melee_attack(), save_attack()],
        legendary=[{"name": "Slam (Costs 1 Action)", "entries": melee_attack()["entries"]}],
        traits=[{"name": "Legendary Resistance (3/Day)", "entries": ["succeeds instead"]}],
    )
    sb = compile_statblock(j)
    assert sb.legendary_action_budget == 3
    assert sb.legendary_resistances == 3
    from grid_env.compiler import CompiledStatblock
    sb2 = CompiledStatblock.from_dict(sb.to_dict())
    assert sb2.name == sb.name
    assert len(sb2.actions) == len(sb.actions)
    assert sb2.legendary_actions[0].cost == Cost.LEGENDARY
