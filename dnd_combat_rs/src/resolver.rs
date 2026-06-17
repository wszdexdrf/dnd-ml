//! Attack and save resolution.
//!
//! Resolves individual attacks and saves, accounting for advantage/disadvantage,
//! cover, conditions, and damage application.

use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::combatant::Combatant;
use crate::compiler::CompiledAction;
use crate::dice::{roll_d20, roll_damage};
use crate::grid::{chebyshev, Cover, Grid, FEET_PER_SQUARE};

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

/// Whether spending a legendary resistance on this effect is worthwhile: dodge a
/// control rider or a save with no consolation half-damage; don't burn one on a
/// damage-only save that already halves on success. Mirrors grid_env.
fn worth_legendary_resistance(action: &CompiledAction) -> bool {
    action.condition.is_some() || !action.half_on_save
}

/// Optional flanking rule: a melee ally directly opposite the attacker across the
/// target grants advantage. Anchor-based approximation, matching grid_env's
/// `_is_flanking`. Computed by the caller (which has the full combatant slice)
/// because the resolver only borrows attacker + target.
pub fn is_flanking(combatants: &[Combatant], attacker_idx: usize, target_idx: usize) -> bool {
    let attacker = &combatants[attacker_idx];
    let target = &combatants[target_idx];
    let (ax, ay) = attacker.position;
    let (tx, ty) = target.position;
    let dx = tx - ax;
    let dy = ty - ay;
    if dx == 0 && dy == 0 {
        return false;
    }
    let sign = |v: i32| (v > 0) as i32 - (v < 0) as i32;
    let opposite = (tx + sign(dx), ty + sign(dy));
    for (i, ally) in combatants.iter().enumerate() {
        if i == attacker_idx || i == target_idx {
            continue;
        }
        if ally.faction != attacker.faction || !ally.is_alive() {
            continue;
        }
        if creature_distance(ally, target) <= FEET_PER_SQUARE
            && ally.occupied_cells().contains(&opposite)
        {
            return true;
        }
    }
    false
}

/// Resolve a single attack roll against a target.
///
/// `flanking` is precomputed by the caller (melee + flanking rule + an opposite
/// ally); the resolver only sees attacker and target so it cannot derive it.
pub fn resolve_attack(
    rng: &mut impl Rng,
    grid: &mut Grid,
    attacker: &mut Combatant,
    target: &mut Combatant,
    action: &CompiledAction,
    flanking: bool,
) -> Outcome {
    let dist = creature_distance(attacker, target);

    // Gather advantage/disadvantage sources
    let (atk_adv, atk_disadv) = attacker.condition_tracker.get_attack_modifiers();
    let (tgt_adv, tgt_disadv) = target.condition_tracker.get_attacked_modifiers(dist);

    let mut advantage = atk_adv || tgt_adv;
    let mut disadvantage = atk_disadv || tgt_disadv;

    // Ranged within 5ft → disadvantage
    if action.is_ranged && dist <= FEET_PER_SQUARE {
        disadvantage = true;
    }

    // Beyond normal range → disadvantage (range_normal is in feet)
    if action.is_ranged && action.range_normal > 0 && dist > action.range_normal {
        disadvantage = true;
    }

    // Flanking grants melee advantage
    if flanking {
        advantage = true;
    }

    // Cover raises the target's AC, but only against ranged/spell attack rolls —
    // a melee weapon swing ignores cover. grid_env gates this the same way.
    let cover_bonus = if action.is_ranged {
        match grid.cover_between(attacker.position, target.position) {
            Cover::Half => Cover::Half.ac_bonus(),
            Cover::ThreeQuarters => Cover::ThreeQuarters.ac_bonus(),
            // Total cover means the target can't be targeted (filtered at the
            // action layer); it grants no AC bonus here.
            _ => 0,
        }
    } else {
        0
    };

    // Roll
    let roll = roll_d20(rng, advantage, disadvantage);
    let nat_1 = roll == 1;
    let nat_20 = roll == 20;
    let total = roll + action.to_hit;
    let effective_ac = target.ac + cover_bonus;

    let hit = !nat_1 && (nat_20 || total >= effective_ac);
    // A crit only exists on a hit (nat 20, or an auto-crit vs paralyzed/etc.).
    let crit = hit && (nat_20 || target.condition_tracker.is_critical_if_hit());

    let mut damage = 0i32;
    let mut condition_applied = None;
    let mut concentration_broken = false;
    let mut used_lr = false;

    if hit {
        damage = roll_damage(rng, action.damage_formula.as_deref(), crit);
        damage = target.apply_damage(damage, action.damage_type.as_deref());

        // Rider effect: a hit that also forces a save (grapple, poison, …). Routed
        // through the same save semantics as a standalone save: auto-fail, save
        // disadvantage, legendary resistance, and a save-ends → 10-round duration.
        if action.save_dc > 0 && target.is_alive() {
            if let Some(ref cond) = action.condition {
                let immune = target.is_immune_to_condition(cond);
                let ability = action.save_ability.as_deref().unwrap_or("dex");
                let auto_fail = target.condition_tracker.auto_fails_save(ability);
                let disadv = target.condition_tracker.get_save_disadvantage(ability);
                let save_roll = if auto_fail { 0 } else { roll_d20(rng, false, disadv) };
                let mut saved = !auto_fail && save_roll + target.save_mod(ability) >= action.save_dc;
                if !saved && !immune && target.legendary_resist_left > 0 && worth_legendary_resistance(action) {
                    target.legendary_resist_left -= 1;
                    saved = true;
                    used_lr = true;
                }
                if !saved && !immune {
                    let duration = if action.condition_save_ends { Some(10) } else { None };
                    if target.apply_condition(cond, Some(attacker.cid.clone()), duration) {
                        condition_applied = Some(cond.clone());
                    }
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
        used_legendary_resistance: used_lr,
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
    // A save action with no parsed DC defaults to DC 10 (matches grid_env).
    let dc = if action.save_dc > 0 { action.save_dc } else { 10 };

    // A condition the target is immune to makes the save's control rider inert; we
    // also won't spend legendary resistance to dodge a harmless effect.
    let immune = action
        .condition
        .as_deref()
        .is_some_and(|c| target.is_immune_to_condition(c));

    // Auto-fail check
    let auto_fail = target.condition_tracker.auto_fails_save(save_stat);
    let disadv = target.condition_tracker.get_save_disadvantage(save_stat);

    let save_roll = if auto_fail {
        0 // auto-fail
    } else {
        roll_d20(rng, false, disadv)
    };
    let save_total = save_roll + target.save_mod(save_stat);
    let mut saved = !auto_fail && save_total >= dc;

    // Legendary Resistance: turn a failed save into a success for a worthwhile
    // effect, but not if the target is already immune to the rider condition.
    let mut used_lr = false;
    if !saved && !immune && target.legendary_resist_left > 0 && worth_legendary_resistance(action) {
        target.legendary_resist_left -= 1;
        saved = true;
        used_lr = true;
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
            if !immune && target.is_alive() {
                let duration = if action.condition_save_ends { Some(10) } else { None };
                if target.apply_condition(cond, Some(attacker.cid.clone()), duration) {
                    condition_applied = Some(cond.clone());
                }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::combatant::{empty_statblock, Stats};
    use crate::grid::{Cell, Grid, Terrain};
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    fn combatant(cid: &str, faction: &str, ac: i32, pos: Cell) -> Combatant {
        let mut c = Combatant::new(
            cid.into(),
            cid.into(),
            faction.into(),
            500, // big HP so it survives the test barrage
            ac,
            Stats { str_: 10, dex: 10, con: 10, int: 10, wis: 10, cha: 10 },
            30,
            "M".into(),
            1.0,
            empty_statblock(),
        );
        c.position = pos;
        c
    }

    fn melee(to_hit: i32) -> CompiledAction {
        let mut a = base_action(to_hit);
        a.is_melee = true;
        a
    }

    fn ranged(to_hit: i32) -> CompiledAction {
        let mut a = base_action(to_hit);
        a.is_ranged = true;
        a.range_normal = 120;
        a.range_long = 120;
        a
    }

    fn base_action(to_hit: i32) -> CompiledAction {
        CompiledAction {
            name: "Strike".into(),
            is_attack: true,
            is_melee: false,
            is_ranged: false,
            is_save: false,
            to_hit,
            reach: 5,
            range_normal: 0,
            range_long: 0,
            damage_formula: Some("1d6".into()),
            damage_type: Some("slashing".into()),
            save_dc: 0,
            save_ability: None,
            condition: None,
            condition_duration: None,
            condition_save_ends: false,
            area_shape: None,
            area_size: 0,
            half_on_save: false,
            max_uses: None,
            recharge_min: None,
            legendary_cost: 0,
            parse_ok: true,
        }
    }

    /// attacker at (0,0), target at (3,0), wall at (2,0) gives the target cover.
    fn grid_with_cover() -> Grid {
        let mut g = Grid::new(10, 10);
        g.set_terrain((2, 0), Terrain::Wall);
        g
    }

    fn landed_count(action: &CompiledAction, with_cover: bool, seed: u64, n: usize) -> usize {
        let mut grid = if with_cover { grid_with_cover() } else { Grid::new(10, 10) };
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut hits = 0;
        for _ in 0..n {
            let mut attacker = combatant("atk", "a", 10, (0, 0));
            let mut target = combatant("tgt", "b", 15, (3, 0));
            let out = resolve_attack(&mut rng, &mut grid, &mut attacker, &mut target, action, false);
            if out.landed {
                hits += 1;
            }
        }
        hits
    }

    #[test]
    fn melee_ignores_cover() {
        // Same seed: a melee swing never reads cover, so the wall changes nothing.
        let a = melee(5);
        assert_eq!(
            landed_count(&a, true, 42, 400),
            landed_count(&a, false, 42, 400),
        );
    }

    #[test]
    fn ranged_attacks_respect_cover() {
        // The same archer lands fewer hits when the target has cover (+AC).
        let a = ranged(5);
        let with = landed_count(&a, true, 42, 400);
        let without = landed_count(&a, false, 42, 400);
        assert!(with < without, "cover should reduce ranged hits: {with} vs {without}");
    }

    #[test]
    fn flanking_requires_opposite_ally_within_reach() {
        // attacker (0,0), target (1,0) -> opposite cell is (2,0).
        let attacker = combatant("atk", "a", 10, (0, 0));
        let target = combatant("tgt", "b", 10, (1, 0));
        let mut ally = combatant("ally", "a", 10, (2, 0));
        let combatants = vec![attacker.clone(), target.clone(), ally.clone()];
        assert!(is_flanking(&combatants, 0, 1));

        // Ally not opposite -> no flank.
        ally.position = (3, 3);
        let combatants = vec![attacker.clone(), target.clone(), ally.clone()];
        assert!(!is_flanking(&combatants, 0, 1));

        // Opposite cell but ally is an enemy -> no flank.
        let mut enemy_ally = combatant("foe", "b", 10, (2, 0));
        enemy_ally.faction = "b".into();
        let combatants = vec![attacker, target, enemy_ally];
        assert!(!is_flanking(&combatants, 0, 1));
    }

    #[test]
    fn rider_save_spends_legendary_resistance() {
        let mut grid = Grid::new(10, 10);
        let mut rng = SmallRng::seed_from_u64(7);
        let mut attacker = combatant("atk", "a", 10, (0, 0));
        let mut target = combatant("tgt", "b", 1, (1, 0)); // AC 1 so the attack always hits
        target.legendary_resist_left = 1;

        let mut action = melee(50); // guaranteed hit
        action.condition = Some("stunned".into());
        action.save_dc = 99; // guaranteed save failure -> LR kicks in
        action.save_ability = Some("con".into());

        let out = resolve_attack(&mut rng, &mut grid, &mut attacker, &mut target, &action, false);

        assert!(out.landed);
        assert!(out.used_legendary_resistance, "failed save should consume LR");
        assert!(out.condition_applied.is_none(), "LR negates the rider condition");
        assert_eq!(target.legendary_resist_left, 0);
        assert!(!target.has_condition("stunned"));
    }
}
