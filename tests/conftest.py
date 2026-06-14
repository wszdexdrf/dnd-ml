"""Shared fixtures and synthetic-monster builders for the grid_env tests.

Synthetic statblocks exercise the real 5etools-tag parser without depending on
the (large) Monster Manual JSON, keeping unit tests fast and deterministic. A
few integration tests load the MM and skip if it is absent."""

from __future__ import annotations

import json
import os
import random

import pytest

from grid_env.combatant import Combatant
from grid_env.game import MarkovGame
from grid_env.grid import Grid

MM_PATH = "5etools-src/data/bestiary/bestiary-mm.json"


def monster_json(
    name="Test Brute",
    hp=30,
    ac=14,
    size="M",
    speed=30,
    stats=None,
    actions=None,
    legendary=None,
    traits=None,
    immune=None,
    cond_immune=None,
):
    stats = stats or {"str": 16, "dex": 12, "con": 14, "int": 6, "wis": 10, "cha": 8}
    j = {
        "name": name,
        "size": [size],
        "type": "monstrosity",
        "ac": [ac],
        "hp": {"average": hp},
        "speed": {"walk": speed},
        "cr": "2",
        **stats,
        "action": actions if actions is not None else [melee_attack()],
    }
    if legendary:
        j["legendary"] = legendary
        j["legendaryActions"] = 3
    if traits:
        j["trait"] = traits
    if immune:
        j["immune"] = immune
    if cond_immune:
        j["conditionImmune"] = cond_immune
    return j


def melee_attack(name="Slam", hit=5, dmg="2d6 + 3", dtype="bludgeoning", reach=5):
    return {
        "name": name,
        "entries": [f"{{@atk mw}} {{@hit {hit}}} to hit, reach {reach} ft., one target. "
                    f"{{@h}}{{@damage {dmg}}}) {dtype} damage."],
    }


def ranged_attack(name="Longbow", hit=4, dmg="1d8 + 2", dtype="piercing", rng="150/600"):
    return {
        "name": name,
        "entries": [f"{{@atk rw}} {{@hit {hit}}} to hit, range {rng} ft., one target. "
                    f"{{@h}}{{@damage {dmg}}}) {dtype} damage."],
    }


def save_attack(name="Poison Spit", dc=13, ability="Constitution", dmg="3d6", dtype="poison",
                condition="poisoned", half=True):
    half_txt = " or half as much damage on a success" if half else ""
    return {
        "name": name,
        "entries": [f"The target must make a DC {{@dc {dc}}} {ability} saving throw, taking "
                    f"{{@damage {dmg}}}) {dtype} damage and is {{@condition {condition}}} on a failure{half_txt}."],
    }


def breath_cone(name="Fire Breath", dc=15, dmg="6d6", dtype="fire", size=30):
    return {
        "name": f"{name} {{@recharge 5}}",
        "entries": [f"The dragon exhales fire in a {size}-foot cone. Each creature must make a "
                    f"DC {{@dc {dc}}} Dexterity saving throw, taking {{@damage {dmg}}}) {dtype} "
                    f"damage on a failed save, or half as much damage on a successful one."],
    }


def emanation_save(name="Wing Buffet", dc=15, dmg="2d6", dtype="bludgeoning", radius=10,
                   condition="prone"):
    """A self-centered emanation save effect ("each creature within N feet")."""
    return {
        "name": name,
        "entries": [f"Each creature within {radius} feet of the dragon must succeed on a "
                    f"{{@dc {dc}}} Dexterity saving throw or take {{@damage {dmg}}}) {dtype} "
                    f"damage and be knocked {{@condition {condition}}}."],
    }


def build_combatant(j, cid, faction, pos):
    return Combatant.from_monster_json(j, cid=cid, faction=faction, position=pos)


@pytest.fixture
def brute():
    return build_combatant(monster_json(), "brute", "monster", (5, 5))


@pytest.fixture
def archer():
    return build_combatant(
        monster_json(name="Archer", hp=20, ac=13, actions=[ranged_attack()]), "archer", "party", (5, 9)
    )


@pytest.fixture
def two_combat(brute, archer):
    return MarkovGame(Grid(20, 20), [brute, archer], rng=random.Random(123))


@pytest.fixture
def mm_monsters():
    if not os.path.exists(MM_PATH):
        pytest.skip("Monster Manual JSON not available")
    with open(MM_PATH) as f:
        data = json.load(f)
    return {m["name"]: m for m in data["monster"]}
