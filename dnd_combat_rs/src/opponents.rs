//! Utility-based AI opponent.
//!
//! Five capability tiers (T0-T4) with a softmax temperature for smooth
//! difficulty tuning.

use rand::Rng;
use rand::rngs::SmallRng;
use rand::SeedableRng;

use crate::actions::{Intent, IntentKind};
use crate::combatant::Combatant;
use crate::compiler::CompiledAction;
use crate::dice::average_damage;
use crate::game::MarkovGame;
use crate::grid::{Cell, FEET_PER_SQUARE};
use crate::resolver::creature_distance;

/// Capability tiers controlling which heuristics the AI uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tier {
    T0Random = 0,
    T1Greedy = 1,
    T2Priority = 2,
    T3Weakness = 3,
    T4Resource = 4,
}

impl From<u8> for Tier {
    fn from(val: u8) -> Self {
        match val {
            0 => Tier::T0Random,
            1 => Tier::T1Greedy,
            2 => Tier::T2Priority,
            3 => Tier::T3Weakness,
            4 => Tier::T4Resource,
            _ => Tier::T2Priority,
        }
    }
}

#[derive(Clone)]
pub struct UtilityPolicy {
    pub tier: Tier,
    pub tau: f64,
    pub rng: SmallRng,
}

impl UtilityPolicy {
    pub fn new(tier: u8, tau: f64, seed: u64) -> Self {
        Self {
            tier: Tier::from(tier),
            tau,
            rng: SmallRng::seed_from_u64(seed),
        }
    }

    /// Choose an action index from the legal intents.
    pub fn choose(&mut self, game: &MarkovGame, actor: &Combatant, intents: &[Intent]) -> Option<usize> {
        if intents.is_empty() {
            return None;
        }
        if self.tier == Tier::T0Random {
            return Some(self.rng.gen_range(0..intents.len()));
        }

        let utilities: Vec<f64> = intents
            .iter()
            .map(|intent| self.score(game, actor, intent))
            .collect();

        Some(self.softmax_sample(&utilities))
    }

    fn score(&self, game: &MarkovGame, actor: &Combatant, intent: &Intent) -> f64 {
        match intent.kind {
            IntentKind::Attack => self.score_attack(game, actor, intent),
            IntentKind::Area => self.score_area(game, actor, intent),
            IntentKind::Move => self.score_move(game, actor, intent),
            IntentKind::Pass => -1.0,
        }
    }

    fn score_attack(&self, game: &MarkovGame, actor: &Combatant, intent: &Intent) -> f64 {
        let target = intent.target_id.as_deref().and_then(|id| game.by_id(id));

        let mut utility: f64 = match target {
            Some(t) => intent
                .components
                .iter()
                .map(|comp| self.attack_value(actor, t, comp))
                .sum(),
            None => 0.0,
        };

        // Target prioritization (T2+)
        if self.tier >= Tier::T2Priority {
            if let Some(t) = target {
                utility *= self.priority_multiplier(t);
            }
        }

        // Expected self-damage from opportunity attacks
        utility -= 4.0 * intent.provokers().len() as f64;
        utility
    }

    /// Expected value of one attack/save component against a target. T1 weights by
    /// hit/fail probability; T3+ also reads resist/vuln matchups and skips control
    /// the target is immune to.
    fn attack_value(&self, _actor: &Combatant, target: &Combatant, comp: &CompiledAction) -> f64 {
        let p_hit = if comp.is_attack {
            let need = (target.ac - comp.to_hit) as f64;
            ((21.0 - need) / 20.0).clamp(0.05, 0.95)
        } else {
            self.save_fail_prob(target, Some(comp))
        };
        let mult = if self.tier >= Tier::T3Weakness {
            target.damage_multiplier(comp.damage_type.as_deref())
        } else {
            1.0
        };
        let mut value = p_hit * average_damage(comp.damage_formula.as_deref()) * mult;
        if let Some(ref cond) = comp.condition {
            if !self.condition_wasted(target, cond) {
                value += p_hit * 6.0; // control is worth a chunk of tempo
            }
        }
        value
    }

    /// T3+ knows not to value a condition the target is immune to.
    fn condition_wasted(&self, target: &Combatant, condition: &str) -> bool {
        self.tier >= Tier::T3Weakness && target.is_immune_to_condition(condition)
    }

    /// Probability the target fails a save. A coin flip below T3; T3+ reads the DC
    /// against the target's save modifier (dump stats become exploitable).
    fn save_fail_prob(&self, target: &Combatant, action: Option<&CompiledAction>) -> f64 {
        let action = match action {
            Some(a) if a.save_dc > 0 => a,
            _ => return 0.5,
        };
        if self.tier < Tier::T3Weakness {
            return 0.5;
        }
        let ability = action.save_ability.as_deref().unwrap_or("dex");
        let need = (action.save_dc - target.save_mod(ability)) as f64;
        ((need - 1.0) / 20.0).clamp(0.05, 0.95)
    }

    fn score_area(&self, game: &MarkovGame, _actor: &Combatant, intent: &Intent) -> f64 {
        let mut utility = 0.0;

        for target_id in &intent.target_ids {
            if let Some(target) = game.by_id(target_id) {
                let mut ev = intent
                    .action
                    .as_ref()
                    .map(|a| average_damage(a.damage_formula.as_deref()))
                    .unwrap_or(0.0);
                if self.tier >= Tier::T3Weakness {
                    if let Some(ref a) = intent.action {
                        ev *= target.damage_multiplier(a.damage_type.as_deref());
                    }
                }
                let mut v = ev * self.save_fail_prob(target, intent.action.as_ref());
                if self.tier >= Tier::T2Priority {
                    v *= self.priority_multiplier(target);
                }
                utility += v;
            }
        }

        // Friendly fire penalty
        utility -= 5.0 * intent.ally_ids.len() as f64;
        utility * self.resource_factor(intent)
    }

    /// T4 economy: damp spending a limited (recharge / X-per-day) area action on too
    /// few targets, so a boss banks its breath weapon for a worthwhile moment.
    fn resource_factor(&self, intent: &Intent) -> f64 {
        if self.tier < Tier::T4Resource {
            return 1.0;
        }
        if intent.kind == IntentKind::Area && intent.action.as_ref().is_some_and(is_limited) {
            return 0.3 + 0.7 * (intent.target_ids.len() as f64 / 2.0).min(1.0);
        }
        1.0
    }

    fn score_move(&self, game: &MarkovGame, actor: &Combatant, intent: &Intent) -> f64 {
        let nearest = game
            .combatants
            .iter()
            .filter(|c| c.faction != actor.faction && c.is_alive())
            .min_by_key(|e| creature_distance(actor, e));
        let nearest = match nearest {
            Some(e) => e,
            None => return 0.0,
        };
        let before = creature_distance(actor, nearest) as f64;
        let after = dest_distance(actor, intent.destination, nearest) as f64;
        0.2 * (before - after) / FEET_PER_SQUARE as f64 - 4.0 * intent.provokers().len() as f64
    }

    fn priority_multiplier(&self, target: &Combatant) -> f64 {
        // Focus low effective-HP and casters/healers.
        let hp_factor = 1.0 + (1.0 - target.current_hp as f64 / (target.max_hp.max(1) as f64));
        let caster = if target.modifier("wis") >= 3
            || target.modifier("cha") >= 3
            || target.modifier("int") >= 3
        {
            1.4
        } else {
            1.0
        };
        hp_factor * caster
    }

    fn softmax_sample(&mut self, utilities: &[f64]) -> usize {
        if self.tau <= 0.0 || utilities.is_empty() {
            // Argmax
            return utilities
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap_or(0);
        }

        let max_u = utilities.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = utilities.iter().map(|u| ((u - max_u) / self.tau).exp()).collect();
        let sum: f64 = exps.iter().sum();

        let mut r = self.rng.gen::<f64>() * sum;
        for (i, &e) in exps.iter().enumerate() {
            r -= e;
            if r <= 0.0 {
                return i;
            }
        }
        utilities.len() - 1
    }
}

/// An action is limited if it has a recharge or per-day cap.
fn is_limited(action: &CompiledAction) -> bool {
    action.recharge_min.is_some() || action.max_uses.is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::combatant::{empty_statblock, Stats};

    fn policy(tier: u8) -> UtilityPolicy {
        UtilityPolicy::new(tier, 0.3, 0)
    }

    fn target_immune_to_fire() -> Combatant {
        let mut c = Combatant::new(
            "t".into(),
            "T".into(),
            "b".into(),
            30,
            14,
            Stats { str_: 10, dex: 10, con: 10, int: 10, wis: 10, cha: 10 },
            30,
            "M".into(),
            1.0,
            empty_statblock(),
        );
        c.damage_immune = vec!["fire".into()];
        c.condition_immunities = vec!["stunned".into()];
        c
    }

    fn fire_attack() -> CompiledAction {
        CompiledAction {
            name: "Fire Lash".into(),
            is_attack: true,
            is_melee: true,
            is_ranged: false,
            is_save: false,
            to_hit: 6,
            reach: 5,
            range_normal: 0,
            range_long: 0,
            damage_formula: Some("3d6".into()),
            damage_type: Some("fire".into()),
            save_dc: 0,
            save_ability: None,
            condition: Some("stunned".into()),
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

    #[test]
    fn t3_exploits_immunity_but_t1_does_not() {
        let target = target_immune_to_fire();
        let comp = fire_attack();

        // T1 ignores type matchups and the wasted condition: still values the hit.
        let t1 = policy(1).attack_value(&target, &target, &comp);
        assert!(t1 > 0.0);

        // T3 reads fire immunity (×0 damage) and skips the immune condition → ~0.
        let t3 = policy(3).attack_value(&target, &target, &comp);
        assert!(t3 < t1);
        assert!(t3.abs() < 1e-9, "fully-immune target should have ~zero value, got {t3}");
    }

    #[test]
    fn caster_threshold_uses_modifier_not_raw_score() {
        // WIS 16 → modifier +3 → caster; WIS 14 → +2 → not a caster.
        let mut caster = target_immune_to_fire();
        caster.stats.wis = 16;
        caster.current_hp = caster.max_hp;
        let mut grunt = target_immune_to_fire();
        grunt.stats.wis = 14;
        grunt.current_hp = grunt.max_hp;

        let p = policy(2);
        assert!(p.priority_multiplier(&caster) > p.priority_multiplier(&grunt));
        // Grunt at full HP, non-caster → multiplier 1.0.
        assert!((p.priority_multiplier(&grunt) - 1.0).abs() < 1e-9);
    }
}

/// Chebyshev distance (feet) from the actor's footprint at `dest` (or current
/// position) to the nearest cell of `enemy`. Mirrors grid_env's `_dest_distance`.
fn dest_distance(actor: &Combatant, dest: Option<Cell>, enemy: &Combatant) -> i32 {
    let dest = match dest {
        Some(d) => d,
        None => return creature_distance(actor, enemy),
    };
    let fp = actor.footprint();
    let e_cells = enemy.occupied_cells();
    let mut best = i32::MAX;
    for dx in 0..fp {
        for dy in 0..fp {
            for (ex, ey) in &e_cells {
                let d = (dest.0 + dx - ex).abs().max((dest.1 + dy - ey).abs());
                if d < best {
                    best = d;
                }
            }
        }
    }
    best * FEET_PER_SQUARE
}
