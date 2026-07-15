"""Layer 2 (rules engine): every roll funnels through one resolver.

Most of 5e tactics is "who has advantage," and the sources are scattered across
conditions, geometry (prone + range, ranged-in-melee, cover), and optional rules
(flanking). Centralizing adv/disadv collection keeps the logic auditable and the
strategy legible. Damage applies resist/immune/vuln; failed saves may be negated
by legendary resistance; any damage triggers the concentration hook.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from grid_env.dice import roll_d20, roll_damage
from grid_env.grid import Cover

if TYPE_CHECKING:
    from grid_env.combatant import Combatant
    from grid_env.compiler import CompiledAction
    from grid_env.game import MarkovGame

Cell = tuple[int, int]


@dataclass
class Outcome:
    kind: str               # "attack" | "save"
    attacker: str           # cid
    target: str             # cid
    action: str
    landed: bool            # attack hit, or target failed the save (effect lands)
    d20: int = 0
    total: int = 0
    threshold: int = 0      # AC for attacks, DC for saves
    advantage: bool = False
    disadvantage: bool = False
    crit: bool = False
    damage: int = 0
    damage_type: str | None = None
    condition_applied: str | None = None
    used_legendary_resistance: bool = False
    concentration_broken: str | None = None
    sources: list[str] = field(default_factory=list)


def creature_distance(a: Combatant, b: Combatant) -> int:
    """Minimum 5-ft distance between two footprints, in feet."""
    best = 10**9
    for (ax, ay) in a.occupied_cells():
        for (bx, by) in b.occupied_cells():
            best = min(best, max(abs(ax - bx), abs(ay - by)))
    return best * 5


def _nearest_cells(a: Combatant, b: Combatant) -> tuple[Cell, Cell]:
    best = 10**9
    pair = (a.position, b.position)
    for ca in a.occupied_cells():
        for cb in b.occupied_cells():
            d = max(abs(ca[0] - cb[0]), abs(ca[1] - cb[1]))
            if d < best:
                best = d
                pair = (ca, cb)
    return pair


def gather_attack_modifiers(
    game: MarkovGame, attacker: Combatant, target: Combatant, action: CompiledAction
) -> tuple[bool, bool, list[str], int]:
    """Return (advantage, disadvantage, sources, cover_ac_bonus) for an attack."""
    dist = creature_distance(attacker, target)
    sources: list[str] = []

    a_adv, a_disadv = attacker.condition_tracker.get_attack_modifiers()
    t_adv, t_disadv = target.condition_tracker.get_attacked_modifiers(dist)
    adv = a_adv or t_adv
    disadv = a_disadv or t_disadv
    if a_adv:
        sources.append("attacker condition (adv)")
    if a_disadv:
        sources.append("attacker condition (disadv)")
    if t_adv:
        sources.append("target condition (adv)")
    if t_disadv:
        sources.append("target condition (disadv)")

    if action.is_ranged and dist <= 5:
        disadv = True
        sources.append("ranged within 5 ft (disadv)")
    if action.is_ranged and action.range_normal and dist > action.range_normal:
        disadv = True
        sources.append("long range (disadv)")

    # optional flanking rule: melee adv when an ally is opposite the target
    cover_bonus = 0
    if action.is_melee and game.flanking_enabled and _is_flanking(game, attacker, target):
        adv = True
        sources.append("flanking (adv)")

    # cover applies to ranged/spell attack rolls (as an AC bonus)
    if action.is_ranged or (action.attack_type and "s" in action.attack_type):
        a_cell, t_cell = _nearest_cells(attacker, target)
        cover = game.grid.cover_between(a_cell, t_cell)
        if cover in (Cover.HALF, Cover.THREE_QUARTERS):
            cover_bonus = cover.value
            sources.append(f"cover (+{cover_bonus} AC)")

    return adv, disadv, sources, cover_bonus


def _is_flanking(game: MarkovGame, attacker: Combatant, target: Combatant) -> bool:
    """A melee ally is flanking if it occupies a cell roughly opposite the
    attacker across the target (approximate, anchor-based)."""
    ax, ay = attacker.position
    tx, ty = target.position
    dx = tx - ax
    dy = ty - ay
    if dx == 0 and dy == 0:
        return False
    sign = lambda v: (v > 0) - (v < 0)  # noqa: E731
    opposite = (tx + sign(dx), ty + sign(dy))
    for ally in game.allies_of(attacker):
        if ally is attacker or not ally.is_alive:
            continue
        if creature_distance(ally, target) <= 5 and opposite in ally.occupied_cells():
            return True
    return False


def resolve_attack(
    rng: random.Random, game: MarkovGame, attacker: Combatant, target: Combatant, action: CompiledAction
) -> Outcome:
    adv, disadv, sources, cover_bonus = gather_attack_modifiers(game, attacker, target, action)
    ac = target.ac + cover_bonus

    nat = roll_d20(rng, advantage=adv, disadvantage=disadv)
    total = nat + (action.to_hit or 0)
    if nat == 1:
        hit, crit = False, False
    elif nat == 20:
        hit, crit = True, True
    else:
        hit = total >= ac
        crit = hit and target.condition_tracker.is_critical_if_hit()

    out = Outcome(
        kind="attack", attacker=attacker.cid, target=target.cid, action=action.name,
        landed=hit, d20=nat, total=total, threshold=ac,
        advantage=adv and not disadv, disadvantage=disadv and not adv, crit=crit,
        damage_type=action.damage_type, sources=sources,
    )
    if hit:
        raw = roll_damage(rng, action.damage_formula, critical=crit)
        out.damage = _apply_damage(rng, game, attacker, target, raw, action.damage_type, out)
        # rider effect: an attack that also forces a save (e.g. grapple, poison)
        if action.save_dc is not None and target.is_alive:
            sub = resolve_save(rng, game, attacker, target, action, damage_already_done=True)
            out.condition_applied = sub.condition_applied
            out.used_legendary_resistance = out.used_legendary_resistance or sub.used_legendary_resistance
    return out


def resolve_save(
    rng: random.Random,
    game: MarkovGame,
    attacker: Combatant,
    target: Combatant,
    action: CompiledAction,
    damage_already_done: bool = False,
) -> Outcome:
    ability = action.save_ability or "dex"
    dc = action.save_dc or 10
    out = Outcome(
        kind="save", attacker=attacker.cid, target=target.cid, action=action.name,
        landed=False, threshold=dc, damage_type=action.damage_type,
    )

    # condition immunity -> the save simply does nothing relevant
    immune = action.condition and target.is_immune_to_condition(action.condition)

    auto_fail = target.condition_tracker.auto_fails_save(ability)
    if auto_fail:
        nat, total, saved = 1, 0, False
    else:
        disadv = target.condition_tracker.get_save_disadvantage(ability)
        nat = roll_d20(rng, disadvantage=disadv)
        total = nat + target.save_mod(ability)
        saved = total >= dc
        out.disadvantage = disadv

    # legendary resistance: turn a failed save into a success for a meaningful effect
    if not saved and not immune and target.legendary_resist_left > 0 and _worth_legendary_resistance(action):
        target.legendary_resist_left -= 1
        saved = True
        out.used_legendary_resistance = True

    out.d20 = nat
    out.total = total
    out.landed = not saved

    # damage on a save action (skip if the attack already rolled damage)
    if not damage_already_done and action.damage_formula:
        if not saved:
            raw = roll_damage(rng, action.damage_formula)
            out.damage = _apply_damage(rng, game, attacker, target, raw, action.damage_type, out)
        elif action.save_half:
            raw = roll_damage(rng, action.damage_formula) // 2
            out.damage = _apply_damage(rng, game, attacker, target, raw, action.damage_type, out)

    # condition rider on a failed save
    if not saved and not immune and action.condition and target.is_alive:
        duration = 10 if action.condition_save_ends else None
        if target.apply_condition(action.condition, source=attacker, duration=duration):
            out.condition_applied = action.condition

    return out


def _apply_damage(
    rng: random.Random, game: MarkovGame, attacker: Combatant, target: Combatant,
    raw: int, damage_type: str | None, out: Outcome,
) -> int:
    dealt = target.apply_damage(raw, damage_type)
    # concentration hook: CON save DC = max(10, half damage taken)
    if dealt > 0 and target.is_alive and target.concentrating_on:
        dc = max(10, dealt // 2)
        if roll_d20(rng) + target.save_mod("con") < dc:
            out.concentration_broken = target.concentrating_on
            target.concentrating_on = None
    return dealt


def _worth_legendary_resistance(action: CompiledAction) -> bool:
    """A simple gate: spend a resistance to dodge control or a save with no
    consolation half-damage. Damage-only saves with half on success are not
    worth it."""
    if action.condition:
        return True
    return not action.save_half
