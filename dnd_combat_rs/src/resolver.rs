//! Attack and save resolution.
//!
//! Resolves individual attacks and saves, accounting for advantage/disadvantage,
//! cover, conditions, and damage application.

use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::combatant::Combatant;
use crate::compiler::CompiledAction;
use crate::dice::{roll_d20, roll_damage};
use crate::grid::{chebyshev, Grid, FEET_PER_SQUARE};

/// The resolved outcome of a single attack or save.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Outcome {
    pub attacker: String,
    pub target: String,
    pub action: String,
    pub kind: String, // "attack" or "save"
    pub landed: bool,
    pub crit: bool,
    pub damage: i32,
    pub damage_type: Option<String>,
    pub condition_applied: Option<String>,
    pub concentration_broken: bool,
    pub used_legendary_resistance: bool,
}

/// Compute creature-to-creature distance (feet) using closest occupied cells.
pub fn creature_distance(a: &Combatant, b: &Combatant) -> i32 {
    let a_cells = a.occupied_cells();
    let b_cells = b.occupied_cells();
    let mut min_dist = i32::MAX;
    for ac in &a_cells {
        for bc in &b_cells {
            let d = chebyshev(*ac, *bc);
            if d < min_dist {
                min_dist = d;
            }
        }
    }
    min_dist
}

/// Resolve a single attack roll against a target.
pub fn resolve_attack(
    rng: &mut impl Rng,
    grid: &mut Grid,
    attacker: &mut Combatant,
    target: &mut Combatant,
    action: &CompiledAction,
) -> Outcome {
    let dist = creature_distance(attacker, target);

    // Gather advantage/disadvantage sources
    let (atk_adv, atk_disadv) = attacker.condition_tracker.get_attack_modifiers();
    let (tgt_adv, tgt_disadv) = target.condition_tracker.get_attacked_modifiers(dist);

    let advantage = atk_adv || tgt_adv;
    let mut disadvantage = atk_disadv || tgt_disadv;

    // Ranged within 5ft → disadvantage
    if action.is_ranged && dist <= FEET_PER_SQUARE {
        disadvantage = true;
    }

    // Long range → disadvantage
    if action.is_ranged && action.range_long > 0 && dist > action.range_normal * FEET_PER_SQUARE {
        disadvantage = true;
    }

    // Cover bonus to AC
    let cover = grid.cover_between(attacker.position, target.position);
    let cover_bonus = cover.ac_bonus();

    // Roll
    let roll = roll_d20(rng, advantage, disadvantage);
    let nat_1 = roll == 1;
    let nat_20 = roll == 20;
    let total = roll + action.to_hit;
    let effective_ac = target.ac + cover_bonus.min(5); // Total cover handled elsewhere

    let crit = nat_20 || target.condition_tracker.is_critical_if_hit();
    let hit = !nat_1 && (nat_20 || total >= effective_ac);

    let mut damage = 0i32;
    let mut condition_applied = None;
    let mut concentration_broken = false;

    if hit {
        damage = roll_damage(rng, action.damage_formula.as_deref(), crit);
        let actual = target.apply_damage(damage, action.damage_type.as_deref());
        damage = actual;

        // Rider condition (save to resist)
        if let Some(ref cond) = action.condition {
            if !target.is_immune_to_condition(cond) {
                // Rider saves are typically CON or WIS
                let save_stat = action.save_ability.as_deref().unwrap_or("con");
                let save_roll = roll_d20(rng, false, target.condition_tracker.get_save_disadvantage(save_stat));
                let save_total = save_roll + target.save_mod(save_stat);

                if save_total < action.save_dc {
                    target.apply_condition(
                        cond,
                        Some(attacker.cid.clone()),
                        action.condition_duration,
                    );
                    condition_applied = Some(cond.clone());
                }
            }
        }

        // Concentration check
        if target.concentrating_on.is_some() && damage > 0 {
            let con_dc = (damage / 2).max(10);
            let con_save = roll_d20(rng, false, false) + target.save_mod("con");
            if con_save < con_dc {
                target.concentrating_on = None;
                concentration_broken = true;
            }
        }
    }

    Outcome {
        attacker: attacker.cid.clone(),
        target: target.cid.clone(),
        action: action.name.clone(),
        kind: "attack".to_string(),
        landed: hit,
        crit,
        damage,
        damage_type: action.damage_type.clone(),
        condition_applied,
        concentration_broken,
        used_legendary_resistance: false,
    }
}

/// Resolve a save-based effect against a target.
pub fn resolve_save(
    rng: &mut impl Rng,
    _grid: &mut Grid,
    attacker: &mut Combatant,
    target: &mut Combatant,
    action: &CompiledAction,
) -> Outcome {
    let save_stat = action.save_ability.as_deref().unwrap_or("dex");

    // Auto-fail check
    let auto_fail = target.condition_tracker.auto_fails_save(save_stat);
    let disadv = target.condition_tracker.get_save_disadvantage(save_stat);

    let save_roll = if auto_fail {
        0 // auto-fail
    } else {
        roll_d20(rng, false, disadv)
    };
    let save_total = save_roll + target.save_mod(save_stat);
    let mut saved = !auto_fail && save_total >= action.save_dc;

    // Legendary Resistance
    let mut used_lr = false;
    if !saved && target.legendary_resist_left > 0 {
        // Use LR if the effect has a condition or no half-damage
        let worth_resisting =
            action.condition.is_some() || !action.half_on_save;
        if worth_resisting {
            target.legendary_resist_left -= 1;
            saved = true;
            used_lr = true;
        }
    }

    let mut damage = 0i32;
    let mut condition_applied = None;
    let mut concentration_broken = false;

    if !saved {
        // Full damage + condition
        if action.damage_formula.is_some() {
            let raw = roll_damage(rng, action.damage_formula.as_deref(), false);
            damage = target.apply_damage(raw, action.damage_type.as_deref());
        }
        if let Some(ref cond) = action.condition {
            if !target.is_immune_to_condition(cond) {
                target.apply_condition(
                    cond,
                    Some(attacker.cid.clone()),
                    action.condition_duration,
                );
                condition_applied = Some(cond.clone());
            }
        }
    } else if action.half_on_save && action.damage_formula.is_some() {
        // Half damage on save
        let raw = roll_damage(rng, action.damage_formula.as_deref(), false);
        damage = target.apply_damage(raw / 2, action.damage_type.as_deref());
    }

    // Concentration check
    if target.concentrating_on.is_some() && damage > 0 {
        let con_dc = (damage / 2).max(10);
        let con_save = roll_d20(rng, false, false) + target.save_mod("con");
        if con_save < con_dc {
            target.concentrating_on = None;
            concentration_broken = true;
        }
    }

    Outcome {
        attacker: attacker.cid.clone(),
        target: target.cid.clone(),
        action: action.name.clone(),
        kind: "save".to_string(),
        landed: !saved,
        crit: false,
        damage,
        damage_type: action.damage_type.clone(),
        condition_applied,
        concentration_broken,
        used_legendary_resistance: used_lr,
    }
}
