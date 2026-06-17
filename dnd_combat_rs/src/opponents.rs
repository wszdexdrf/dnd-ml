//! Utility-based AI opponent.
//!
//! Five capability tiers (T0-T4) with a softmax temperature for smooth
//! difficulty tuning.

use rand::Rng;
use rand::rngs::SmallRng;
use rand::SeedableRng;

use crate::actions::{Intent, IntentKind};
use crate::combatant::Combatant;
use crate::dice::average_damage;
use crate::game::MarkovGame;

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

    fn score_attack(&self, game: &MarkovGame, _actor: &Combatant, intent: &Intent) -> f64 {
        let mut utility = 0.0;

        for comp in &intent.components {
            let dmg = average_damage(comp.damage_formula.as_deref());
            utility += dmg;
        }

        // Priority multiplier (T2+)
        if self.tier >= Tier::T2Priority {
            if let Some(ref target_id) = intent.target_id {
                if let Some(target) = game.by_id(target_id) {
                    utility *= self.priority_multiplier(target);
                }
            }
        }

        // OA penalty
        let oa_count = intent.provokers().len() as f64;
        utility -= 4.0 * oa_count;

        utility
    }

    fn score_area(&self, game: &MarkovGame, _actor: &Combatant, intent: &Intent) -> f64 {
        let mut utility = 0.0;

        if let Some(ref action) = intent.action {
            let base_dmg = average_damage(action.damage_formula.as_deref());
            for target_id in &intent.target_ids {
                if let Some(target) = game.by_id(target_id) {
                    let priority = if self.tier >= Tier::T2Priority {
                        self.priority_multiplier(target)
                    } else {
                        1.0
                    };
                    // Approximate p(fail save) as 0.5
                    utility += base_dmg * 0.5 * priority;
                }
            }
        }

        // Friendly fire penalty
        utility -= 5.0 * intent.ally_ids.len() as f64;

        utility
    }

    fn score_move(&self, _game: &MarkovGame, _actor: &Combatant, intent: &Intent) -> f64 {
        // Simple distance-based scoring
        let oa_count = intent.provokers().len() as f64;
        0.2 - 4.0 * oa_count
    }

    fn priority_multiplier(&self, target: &Combatant) -> f64 {
        let hp_factor = 1.0 + (1.0 - target.current_hp as f64 / target.max_hp as f64);
        let caster = if target.stats.get("wis") >= 14
            || target.stats.get("cha") >= 14
            || target.stats.get("int") >= 14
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
