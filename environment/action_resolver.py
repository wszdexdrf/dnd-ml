from __future__ import annotations

import contextlib
import random
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from environment.combat_event import ScenarioType

if TYPE_CHECKING:
    from environment.action import Action
    from environment.actor import Actor


@dataclass
class ActionResult:
    """Outcome of a resolved combat action."""

    attacker_name: str
    target_name: str
    action_name: str
    scenario_type: ScenarioType
    d20_roll: int  # Natural roll (before modifiers)
    total_roll: int  # With modifiers applied
    target_value: int  # AC for attacks, DC for saves
    advantage: bool
    disadvantage: bool
    success: bool  # True if attack hit or save was failed by target
    is_critical: bool
    damage_dealt: int
    condition_applied: str | None
    secondary_save: ActionResult | None = None  # Save triggered on hit (e.g. DC 14 STR save for grapple)


def roll_d20(rng: random.Random, advantage: bool = False, disadvantage: bool = False) -> int:
    """Roll a d20 with optional advantage/disadvantage.

    If both advantage and disadvantage are present, they cancel → flat roll.
    """
    if advantage and disadvantage:
        # They cancel out
        return rng.randint(1, 20)
    elif advantage:
        return max(rng.randint(1, 20), rng.randint(1, 20))
    elif disadvantage:
        return min(rng.randint(1, 20), rng.randint(1, 20))
    else:
        return rng.randint(1, 20)


def roll_damage(rng: random.Random, formula: str, critical: bool = False) -> int:
    """Roll damage from a formula like '2d6 + 5'.

    On critical hit, dice are doubled (but not the flat modifier).
    """
    if not formula or formula == '0':
        return 0

    total = 0
    # Parse formula: handle patterns like "2d6 + 5", "1d8", "3d10 + 4"
    # Split on + and - while keeping the sign
    parts = re.split(r'\s*([+-])\s*', formula.strip())

    sign = 1
    for part in parts:
        part = part.strip()
        if part == '+':
            sign = 1
            continue
        elif part == '-':
            sign = -1
            continue
        elif not part:
            continue

        dice_match = re.match(r'^(\d+)d(\d+)$', part)
        if dice_match:
            num_dice = int(dice_match.group(1))
            die_size = int(dice_match.group(2))
            # Double dice on critical
            rolls = num_dice * 2 if critical else num_dice
            for _ in range(rolls):
                total += sign * rng.randint(1, die_size)
        else:
            # Flat modifier
            with contextlib.suppress(ValueError):
                total += sign * int(part)
        sign = 1  # Reset sign after consuming a term

    return max(0, total)


def resolve_action(
    rng: random.Random,
    attacker: Actor,
    target: Actor,
    action: Action,
    scenario_type: ScenarioType,
    distance: int = 5,
) -> ActionResult:
    """Resolve an action, dispatching to attack, save, or escape resolution."""
    if scenario_type == ScenarioType.ATTACK:
        return _resolve_attack(rng, attacker, target, action, distance)
    elif scenario_type == ScenarioType.ESCAPE:
        return _resolve_escape(rng, attacker, target, action)
    else:
        return _resolve_save(rng, attacker, target, action)


def _resolve_attack(
    rng: random.Random,
    attacker: Actor,
    target: Actor,
    action: Action,
    distance: int = 5,
) -> ActionResult:
    """Resolve a melee/ranged attack action."""
    # Compute advantage/disadvantage from conditions
    atk_adv, atk_disadv = attacker.condition_tracker.get_attack_modifiers()
    tgt_adv, tgt_disadv = target.condition_tracker.get_attacked_modifiers(distance)

    # Ranged attack while hostile is within 5 ft → disadvantage
    if action.is_ranged and distance <= 5:
        atk_disadv = True

    # Ranged attack at long range → disadvantage
    if action.is_ranged and action.range_normal and distance > action.range_normal:
        atk_disadv = True

    # Combine: attacker's own advantage + advantage from target's state
    has_advantage = atk_adv or tgt_adv
    has_disadvantage = atk_disadv or tgt_disadv

    # Roll
    natural_roll = roll_d20(rng, advantage=has_advantage, disadvantage=has_disadvantage)
    total_roll = natural_roll + action.hit_bonus
    target_ac = target.ac

    # Nat 20 = auto-hit + crit; Nat 1 = auto-miss
    is_nat_20 = natural_roll == 20
    is_nat_1 = natural_roll == 1

    if is_nat_1:
        hit = False
    elif is_nat_20:
        hit = True
    else:
        hit = total_roll >= target_ac

    # Critical hit: nat 20 OR target has condition that makes hits crits
    is_critical = False
    if hit:
        is_critical = is_nat_20 or target.condition_tracker.is_critical_if_hit()

    # Damage
    damage_dealt = 0
    condition_applied = None
    secondary_save: ActionResult | None = None

    if hit:
        damage_dealt = roll_damage(rng, action.damage_formula, critical=is_critical)
        target.take_damage(damage_dealt)

        # Some attack actions also trigger a saving throw on hit
        if action.save_dc is not None:
            if action.save_stat is not None:
                secondary_save = _resolve_save(rng, attacker, target, action)
            else:
                # No explicit save stat (grapple/constrict) — target uses best of STR/DEX
                secondary_save = _resolve_escape(rng, attacker, target, action)
            if secondary_save.success and secondary_save.condition_applied:
                condition_applied = secondary_save.condition_applied

    return ActionResult(
        attacker_name=attacker.name,
        target_name=target.name,
        action_name=action.name,
        scenario_type=ScenarioType.ATTACK,
        d20_roll=natural_roll,
        total_roll=total_roll,
        target_value=target_ac,
        advantage=has_advantage and not has_disadvantage,
        disadvantage=has_disadvantage and not has_advantage,
        success=hit,
        is_critical=is_critical,
        damage_dealt=damage_dealt,
        condition_applied=condition_applied,
        secondary_save=secondary_save,
    )


def _resolve_save(
    rng: random.Random,
    attacker: Actor,
    target: Actor,
    action: Action,
) -> ActionResult:
    """Resolve a saving throw action.

    'success' in the result means the save FAILED (i.e., the attacker's action succeeded).
    """
    save_stat = action.save_stat
    save_dc = action.save_dc
    condition_name = action.save_condition

    # Check condition immunity — if immune, the save auto-succeeds (no effect)
    if condition_name and target.is_immune_to_condition(condition_name):
        return ActionResult(
            attacker_name=attacker.name,
            target_name=target.name,
            action_name=action.name,
            scenario_type=ScenarioType.SAVE,
            d20_roll=0,
            total_roll=0,
            target_value=save_dc,
            advantage=False,
            disadvantage=False,
            success=False,  # Attacker's action did NOT succeed
            is_critical=False,
            damage_dealt=0,
            condition_applied=None,
        )

    # Check auto-fail saves (paralyzed/stunned/petrified/unconscious for STR/DEX)
    if target.condition_tracker.auto_fails_save(save_stat):
        # Auto-fail: apply condition and/or damage
        damage_dealt = 0
        if action.save_damage_formula:
            damage_dealt = roll_damage(rng, action.save_damage_formula, critical=False)
            target.take_damage(damage_dealt)

        condition_applied = None
        if condition_name:
            applied = target.apply_condition(condition_name, source=attacker)
            if applied:
                condition_applied = condition_name

        return ActionResult(
            attacker_name=attacker.name,
            target_name=target.name,
            action_name=action.name,
            scenario_type=ScenarioType.SAVE,
            d20_roll=1,  # Represent auto-fail as nat 1
            total_roll=0,
            target_value=save_dc,
            advantage=False,
            disadvantage=False,
            success=True,  # Attacker's action succeeded (target failed save)
            is_critical=False,
            damage_dealt=damage_dealt,
            condition_applied=condition_applied,
        )

    # Compute save disadvantage from conditions
    has_save_disadvantage = target.condition_tracker.get_save_disadvantage(save_stat)

    # Roll the save
    save_modifier = target.get_save_modifier(save_stat)
    natural_roll = roll_d20(rng, advantage=False, disadvantage=has_save_disadvantage)
    total_roll = natural_roll + save_modifier

    # Determine success (target perspective: >= DC means they succeed)
    target_saved = total_roll >= save_dc

    damage_dealt = 0
    condition_applied = None

    if not target_saved:
        # Target failed the save — attacker's action succeeds
        if action.save_damage_formula:
            damage_dealt = roll_damage(rng, action.save_damage_formula, critical=False)
            target.take_damage(damage_dealt)

        if condition_name:
            applied = target.apply_condition(condition_name, source=attacker)
            if applied:
                condition_applied = condition_name

    return ActionResult(
        attacker_name=attacker.name,
        target_name=target.name,
        action_name=action.name,
        scenario_type=ScenarioType.SAVE,
        d20_roll=natural_roll,
        total_roll=total_roll,
        target_value=save_dc,
        advantage=False,
        disadvantage=has_save_disadvantage,
        success=not target_saved,  # 'success' = attacker's action succeeded
        is_critical=False,
        damage_dealt=damage_dealt,
        condition_applied=condition_applied,
    )


DEFAULT_ESCAPE_CONDITION = "grappled"


def _resolve_escape(
    rng: random.Random,
    attacker: Actor,
    target: Actor,
    action: Action,
) -> ActionResult:
    """Resolve an escape attempt.

    The target chooses the better of STR (Athletics) or DEX (Acrobatics) to contest
    the action's save_dc. There is no explicit save_stat on the action for escapes.
    Defaults to applying 'grappled' if no explicit condition is specified.
    """
    save_dc = action.save_dc
    condition_name = action.save_condition or DEFAULT_ESCAPE_CONDITION

    # Check condition immunity
    if condition_name and target.is_immune_to_condition(condition_name):
        return ActionResult(
            attacker_name=attacker.name,
            target_name=target.name,
            action_name=action.name,
            scenario_type=ScenarioType.ESCAPE,
            d20_roll=0,
            total_roll=0,
            target_value=save_dc,
            advantage=False,
            disadvantage=False,
            success=False,
            is_critical=False,
            damage_dealt=0,
            condition_applied=None,
        )

    # Choose the better of STR or DEX for the escape
    str_mod = target.get_save_modifier("str")
    dex_mod = target.get_save_modifier("dex")
    if str_mod >= dex_mod:
        save_stat = "str"
        save_modifier = str_mod
    else:
        save_stat = "dex"
        save_modifier = dex_mod

    # Check auto-fail (paralyzed/stunned auto-fail both STR and DEX)
    if target.condition_tracker.auto_fails_save(save_stat):
        damage_dealt = 0
        if action.save_damage_formula:
            damage_dealt = roll_damage(rng, action.save_damage_formula, critical=False)
            target.take_damage(damage_dealt)

        condition_applied = None
        if condition_name:
            applied = target.apply_condition(condition_name, source=attacker)
            if applied:
                condition_applied = condition_name

        return ActionResult(
            attacker_name=attacker.name,
            target_name=target.name,
            action_name=action.name,
            scenario_type=ScenarioType.ESCAPE,
            d20_roll=1,
            total_roll=0,
            target_value=save_dc,
            advantage=False,
            disadvantage=False,
            success=True,
            is_critical=False,
            damage_dealt=damage_dealt,
            condition_applied=condition_applied,
        )

    # Compute save disadvantage from conditions for the chosen stat
    has_save_disadvantage = target.condition_tracker.get_save_disadvantage(save_stat)

    # Roll the escape
    natural_roll = roll_d20(rng, advantage=False, disadvantage=has_save_disadvantage)
    total_roll = natural_roll + save_modifier

    # Target needs to meet or beat the DC to escape
    target_escaped = total_roll >= save_dc

    damage_dealt = 0
    condition_applied = None

    if not target_escaped:
        if action.save_damage_formula:
            damage_dealt = roll_damage(rng, action.save_damage_formula, critical=False)
            target.take_damage(damage_dealt)

        if condition_name:
            applied = target.apply_condition(condition_name, source=attacker)
            if applied:
                condition_applied = condition_name

    return ActionResult(
        attacker_name=attacker.name,
        target_name=target.name,
        action_name=action.name,
        scenario_type=ScenarioType.ESCAPE,
        d20_roll=natural_roll,
        total_roll=total_roll,
        target_value=save_dc,
        advantage=False,
        disadvantage=has_save_disadvantage,
        success=not target_escaped,
        is_critical=False,
        damage_dealt=damage_dealt,
        condition_applied=condition_applied,
    )
