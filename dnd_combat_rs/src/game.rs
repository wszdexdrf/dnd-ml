//! The multi-agent Markov game.
//!
//! A deterministic, fully-serializable turn-based game. Owns the grid, combatants,
//! initiative, turn/round loop, and a single seeded PRNG. Reward-agnostic: `step`
//! returns raw quantities in StepInfo.

use rand::Rng;
use rand::rngs::SmallRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::actions::{Intent, IntentKind, legal_intents};
use crate::arena::StepArena;
use crate::combatant::Combatant;
use crate::compiler::CompiledAction;
use crate::dice::average_damage;
use crate::grid::Grid;
use crate::resolver::{Outcome, resolve_attack, resolve_save};

/// Raw, reward-agnostic quantities produced by one decision.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepInfo {
    pub actor: String,
    pub faction: String,
    pub legendary: bool,
    pub damage_dealt: i32,
    pub damage_taken: i32,
    pub conditions_inflicted: i32,
    pub resources_spent: i32,
    pub kills: i32,
    pub round: u32,
    pub done: bool,
    pub winner_faction: Option<String>,
    pub outcomes: Vec<Outcome>,
    pub opportunity_attacks: Vec<Outcome>,
}

#[derive(Clone)]
pub struct MarkovGame {
    pub grid: Grid,
    pub combatants: Vec<Combatant>,
    pub rng: SmallRng,
    pub flanking_enabled: bool,
    pub round_number: u32,
    pub turn_index: usize,
    pub log: Vec<Outcome>,
    pub arena: StepArena,
    initiative: Vec<usize>, // indices into combatants
    legendary_queue: Vec<usize>,
    pending_turn_idx: Option<usize>,
}

impl MarkovGame {
    pub fn new(
        grid: Grid,
        combatants: Vec<Combatant>,
        seed: u64,
        flanking_enabled: bool,
    ) -> Self {
        let mut rng = SmallRng::seed_from_u64(seed);
        let initiative = Self::roll_initiative(&combatants, &mut rng);
        let arena = StepArena::new(grid.width, grid.height);

        let mut game = Self {
            grid,
            combatants,
            rng,
            flanking_enabled,
            round_number: 1,
            turn_index: 0,
            log: Vec::new(),
            arena,
            initiative,
            legendary_queue: Vec::new(),
            pending_turn_idx: None,
        };
        let first_idx = game.initiative[0];
        game.begin_turn(first_idx);
        game
    }

    // -- registry / queries ---

    pub fn by_id(&self, cid: &str) -> Option<&Combatant> {
        self.combatants.iter().find(|c| c.cid == cid)
    }

    pub fn by_id_mut(&mut self, cid: &str) -> Option<&mut Combatant> {
        self.combatants.iter_mut().find(|c| c.cid == cid)
    }

    fn idx_by_id(&self, cid: &str) -> Option<usize> {
        self.combatants.iter().position(|c| c.cid == cid)
    }

    pub fn living_combatants(&self) -> Vec<&Combatant> {
        self.combatants.iter().filter(|c| c.is_alive()).collect()
    }

    pub fn factions_alive(&self) -> std::collections::HashSet<&str> {
        self.combatants
            .iter()
            .filter(|c| c.is_alive())
            .map(|c| c.faction.as_str())
            .collect()
    }

    pub fn is_over(&self) -> bool {
        self.factions_alive().len() <= 1
    }

    pub fn winner_faction(&self) -> Option<&str> {
        let alive = self.factions_alive();
        if alive.len() == 1 {
            alive.into_iter().next()
        } else {
            None
        }
    }

    // -- decision pointer ---

    pub fn current_decider(&self) -> (&Combatant, bool) {
        if let Some(&idx) = self.legendary_queue.first() {
            (&self.combatants[idx], true)
        } else {
            let idx = self.initiative[self.turn_index];
            (&self.combatants[idx], false)
        }
    }

    pub fn current_decider_idx(&self) -> (usize, bool) {
        if let Some(&idx) = self.legendary_queue.first() {
            (idx, true)
        } else {
            (self.initiative[self.turn_index], false)
        }
    }

    pub fn legal_intents(&self) -> Vec<Intent> {
        let (idx, legendary) = self.current_decider_idx();
        legal_intents(&self.combatants, idx, &self.grid, legendary)
    }

    pub fn action_available(&self, actor: &Combatant, action: &CompiledAction) -> bool {
        if action.max_uses.is_some() {
            if *actor.action_uses.get(&action.name).unwrap_or(&0) <= 0 {
                return false;
            }
        }
        if action.recharge_min.is_some() {
            if !actor.recharge_ready.get(&action.name).copied().unwrap_or(true) {
                return false;
            }
        }
        true
    }

    // -- main step ---

    pub fn step(&mut self, intent: Option<&Intent>) -> StepInfo {
        let (actor_idx, legendary) = self.current_decider_idx();
        let actor_cid = self.combatants[actor_idx].cid.clone();
        let actor_faction = self.combatants[actor_idx].faction.clone();

        let mut info = StepInfo {
            actor: actor_cid.clone(),
            faction: actor_faction,
            legendary,
            damage_dealt: 0,
            damage_taken: 0,
            conditions_inflicted: 0,
            resources_spent: 0,
            kills: 0,
            round: self.round_number,
            done: false,
            winner_faction: None,
            outcomes: Vec::new(),
            opportunity_attacks: Vec::new(),
        };

        if let Some(intent) = intent {
            if intent.kind != IntentKind::Pass {
                self.execute(actor_idx, intent, &mut info);
            }
        }

        self.check_kills(&mut info);
        info.done = self.is_over();
        info.winner_faction = self.winner_faction().map(|s| s.to_string());

        if !info.done {
            self.advance(actor_idx, legendary, intent);
            info.round = self.round_number;
        }

        info
    }

    // -- execution ---

    /// Get two mutable references to different combatants safely.
    fn two_mut(combatants: &mut [Combatant], a: usize, b: usize) -> (&mut Combatant, &mut Combatant) {
        assert_ne!(a, b, "cannot borrow same combatant mutably twice");
        if a < b {
            let (left, right) = combatants.split_at_mut(b);
            (&mut left[a], &mut right[0])
        } else {
            let (left, right) = combatants.split_at_mut(a);
            (&mut right[0], &mut left[b])
        }
    }

    fn execute(&mut self, actor_idx: usize, intent: &Intent, info: &mut StepInfo) {
        // Movement (with OA)
        if let Some(dest) = intent.destination {
            if dest != self.combatants[actor_idx].position {
                self.move_actor(actor_idx, intent, info);
                if !self.combatants[actor_idx].is_alive() {
                    return;
                }
            }
        }

        match intent.kind {
            IntentKind::Attack => {
                if let Some(ref target_id) = intent.target_id {
                    if let Some(ref action) = intent.action {
                        self.consume_action(actor_idx, action, intent, info);
                    }
                    let target_id = target_id.clone();
                    for comp in &intent.components {
                        let target_idx = match self.idx_by_id(&target_id) {
                            Some(idx) => idx,
                            None => continue,
                        };
                        if !self.combatants[target_idx].is_alive() {
                            break;
                        }
                        let flanking = self.flanking_enabled
                            && comp.is_melee
                            && crate::resolver::is_flanking(&self.combatants, actor_idx, target_idx);
                        let (attacker, target) = Self::two_mut(&mut self.combatants, actor_idx, target_idx);
                        let out = resolve_attack(
                            &mut self.rng,
                            &mut self.grid,
                            attacker,
                            target,
                            comp,
                            flanking,
                        );
                        self.log.push(out.clone());
                        info.damage_dealt += out.damage;
                        if out.condition_applied.is_some() {
                            info.conditions_inflicted += 1;
                        }
                        info.outcomes.push(out);
                    }
                }
            }
            IntentKind::Area => {
                if let Some(ref action) = intent.action {
                    self.consume_action(actor_idx, action, intent, info);
                    let action = action.clone();
                    let target_ids = intent.target_ids.clone();
                    let ally_ids = intent.ally_ids.clone();

                    for target_id in &target_ids {
                        let target_idx = match self.idx_by_id(target_id) {
                            Some(idx) => idx,
                            None => continue,
                        };
                        if !self.combatants[target_idx].is_alive() {
                            continue;
                        }
                        let (attacker, target) = Self::two_mut(&mut self.combatants, actor_idx, target_idx);
                        let out = resolve_save(
                            &mut self.rng,
                            &mut self.grid,
                            attacker,
                            target,
                            &action,
                        );
                        self.log.push(out.clone());
                        info.damage_dealt += out.damage;
                        if out.condition_applied.is_some() {
                            info.conditions_inflicted += 1;
                        }
                        info.outcomes.push(out);
                    }
                    // Friendly fire
                    for ally_id in &ally_ids {
                        let ally_idx = match self.idx_by_id(ally_id) {
                            Some(idx) => idx,
                            None => continue,
                        };
                        if !self.combatants[ally_idx].is_alive() {
                            continue;
                        }
                        let (attacker, ally) = Self::two_mut(&mut self.combatants, actor_idx, ally_idx);
                        let _ = resolve_save(
                            &mut self.rng,
                            &mut self.grid,
                            attacker,
                            ally,
                            &action,
                        );
                    }
                }
            }
            _ => {}
        }
    }

    fn move_actor(&mut self, actor_idx: usize, intent: &Intent, info: &mut StepInfo) {
        let dest = intent.destination.unwrap();
        let provokers: Vec<String> = if intent.is_disengage {
            Vec::new()
        } else {
            intent.provokers().to_vec()
        };

        self.combatants[actor_idx].position = dest;

        // Resolve opportunity attacks
        for provoker_cid in &provokers {
            let provoker_idx = match self.idx_by_id(provoker_cid) {
                Some(idx) => idx,
                None => continue,
            };
            if !self.combatants[provoker_idx].is_alive()
                || self.combatants[provoker_idx].reaction_used
                || !self.combatants[provoker_idx].can_act()
            {
                continue;
            }
            let oa_action = match self.best_melee_action(provoker_idx) {
                Some(a) => a,
                None => continue,
            };
            self.combatants[provoker_idx].reaction_used = true;
            let flanking = self.flanking_enabled
                && oa_action.is_melee
                && crate::resolver::is_flanking(&self.combatants, provoker_idx, actor_idx);
            let (provoker, actor) = Self::two_mut(&mut self.combatants, provoker_idx, actor_idx);
            let out = resolve_attack(
                &mut self.rng,
                &mut self.grid,
                provoker,
                actor,
                &oa_action,
                flanking,
            );
            info.damage_taken += out.damage;
            info.opportunity_attacks.push(out.clone());
            self.log.push(out);
            if !self.combatants[actor_idx].is_alive() {
                return;
            }
        }
    }

    fn consume_action(
        &mut self,
        actor_idx: usize,
        action: &CompiledAction,
        intent: &Intent,
        info: &mut StepInfo,
    ) {
        let actor = &mut self.combatants[actor_idx];
        let mut spent = 0;
        if action.max_uses.is_some() {
            let uses = actor.action_uses.entry(action.name.clone()).or_insert(1);
            *uses -= 1;
            spent += 1;
        }
        if action.recharge_min.is_some() {
            actor.recharge_ready.insert(action.name.clone(), false);
            spent += 1;
        }
        if intent.is_disengage {
            spent += 1;
        }
        info.resources_spent += spent;
        if action.condition.is_some() && action.condition_save_ends {
            actor.concentrating_on = Some(action.name.clone());
        }
    }

    fn check_kills(&mut self, info: &mut StepInfo) {
        let actor_faction = info.faction.clone();
        for c in &mut self.combatants {
            // Count each enemy death exactly once, the step in which it happens.
            if c.faction != actor_faction && !c.is_alive() && !c.counted_dead {
                c.counted_dead = true;
                info.kills += 1;
            }
        }
    }

    // -- turn loop ---

    fn advance(&mut self, actor_idx: usize, legendary: bool, intent: Option<&Intent>) {
        if legendary {
            let consumed = if let Some(intent) = intent {
                if intent.kind != IntentKind::Pass {
                    if let Some(ref action) = intent.action {
                        action.legendary_cost.max(1)
                    } else {
                        1
                    }
                } else {
                    0
                }
            } else {
                0
            };
            self.combatants[actor_idx].legendary_actions_left -= consumed;

            let passed = intent.is_none() || intent.is_some_and(|i| i.kind == IntentKind::Pass);
            let still_has = self.combatants[actor_idx].legendary_actions_left > 0
                && !passed
                && self.combatants[actor_idx].is_alive();

            if !still_has {
                self.legendary_queue.remove(0);
            }
            self.maybe_begin_pending_turn();
            return;
        }

        // Tick actor's conditions
        self.combatants[actor_idx].condition_tracker.tick();

        // Advance main pointer
        self.advance_main_pointer();

        // Open legendary windows
        self.legendary_queue = self
            .combatants
            .iter()
            .enumerate()
            .filter(|(idx, c)| {
                *idx != actor_idx
                    && c.is_alive()
                    && c.statblock.legendary_action_budget > 0
                    && c.legendary_actions_left > 0
            })
            .map(|(idx, _)| idx)
            .collect();

        self.maybe_begin_pending_turn();
    }

    fn maybe_begin_pending_turn(&mut self) {
        if self.legendary_queue.is_empty() {
            if let Some(idx) = self.pending_turn_idx.take() {
                self.begin_turn(idx);
            }
        }
    }

    fn advance_main_pointer(&mut self) {
        let n = self.initiative.len();
        for _ in 0..n {
            self.turn_index += 1;
            if self.turn_index >= n {
                self.turn_index = 0;
                self.round_number += 1;
            }
            let idx = self.initiative[self.turn_index];
            if self.combatants[idx].is_alive() {
                self.pending_turn_idx = Some(idx);
                return;
            }
        }
    }

    fn begin_turn(&mut self, idx: usize) {
        let budget = self.combatants[idx].statblock.legendary_action_budget;
        self.combatants[idx].reaction_used = false;
        self.combatants[idx].legendary_actions_left = budget;

        // Recharge rolls
        let recharge_actions: Vec<(String, i32)> = self.combatants[idx]
            .statblock
            .all_actions()
            .filter_map(|a| {
                a.recharge_min.map(|min| (a.name.clone(), min))
            })
            .collect();

        for (name, min) in recharge_actions {
            let not_ready = self.combatants[idx]
                .recharge_ready
                .get(&name)
                .copied()
                .unwrap_or(true)
                == false;
            if not_ready {
                let roll = self.rng.gen_range(1..=6);
                if roll >= min {
                    self.combatants[idx].recharge_ready.insert(name, true);
                }
            }
        }
    }

    fn roll_initiative(combatants: &[Combatant], rng: &mut impl Rng) -> Vec<usize> {
        let mut order: Vec<(usize, i32, i32)> = combatants
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                let roll = rng.gen_range(1..=20) + c.modifier("dex");
                (idx, roll, c.modifier("dex"))
            })
            .collect();
        order.sort_by(|a, b| b.1.cmp(&a.1).then(b.2.cmp(&a.2)));
        order.into_iter().map(|(idx, _, _)| idx).collect()
    }

    fn best_melee_action(&self, idx: usize) -> Option<CompiledAction> {
        let actor = &self.combatants[idx];
        let mut best: Option<CompiledAction> = None;
        let mut best_dmg = -1.0f64;
        for action in &actor.statblock.actions {
            if action.is_attack && action.is_melee && self.action_available(actor, action) {
                let dmg = average_damage(action.damage_formula.as_deref());
                if dmg > best_dmg {
                    best_dmg = dmg;
                    best = Some(action.clone());
                }
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::combatant::{empty_statblock, Stats};

    fn combatant(cid: &str, faction: &str) -> Combatant {
        Combatant::new(
            cid.into(),
            cid.into(),
            faction.into(),
            20,
            12,
            Stats { str_: 10, dex: 10, con: 10, int: 10, wis: 10, cha: 10 },
            30,
            "M".into(),
            1.0,
            empty_statblock(),
        )
    }

    fn blank_info(faction: &str) -> StepInfo {
        StepInfo {
            actor: String::new(),
            faction: faction.into(),
            legendary: false,
            damage_dealt: 0,
            damage_taken: 0,
            conditions_inflicted: 0,
            resources_spent: 0,
            kills: 0,
            round: 1,
            done: false,
            winner_faction: None,
            outcomes: Vec::new(),
            opportunity_attacks: Vec::new(),
        }
    }

    #[test]
    fn kills_counted_once_per_death() {
        let grid = Grid::new(10, 10);
        let a = combatant("boss", "monster");
        let b = combatant("pc0", "party");
        let mut game = MarkovGame::new(grid, vec![a, b], 1, false);

        // Kill the party member.
        game.combatants[1].current_hp = 0;

        // From the monster's perspective, the dead party member is one kill...
        let mut info1 = blank_info("monster");
        game.check_kills(&mut info1);
        assert_eq!(info1.kills, 1);

        // ...but it is never tallied a second time.
        let mut info2 = blank_info("monster");
        game.check_kills(&mut info2);
        assert_eq!(info2.kills, 0);
    }

    #[test]
    fn no_kill_for_own_faction_death() {
        let grid = Grid::new(10, 10);
        let a = combatant("boss", "monster");
        let b = combatant("pc0", "party");
        let mut game = MarkovGame::new(grid, vec![a, b], 1, false);
        game.combatants[1].current_hp = 0;

        // The party actor does not "kill" its own dead member.
        let mut info = blank_info("party");
        game.check_kills(&mut info);
        assert_eq!(info.kills, 0);
    }
}
