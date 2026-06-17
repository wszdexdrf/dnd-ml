//! Batch environment for parallel training rollouts.
//!
//! Runs N games concurrently using Rayon, collecting observations and rewards
//! for reinforcement learning training loops.

#[cfg(feature = "training")]
use rayon::prelude::*;

use crate::actions::Intent;
use crate::combatant::Combatant;
use crate::game::{MarkovGame, StepInfo};
use crate::opponents::UtilityPolicy;
use crate::scenario::Scenario;

/// Result of stepping one game in the batch.
#[derive(Debug, Clone)]
pub struct BatchStepResult {
    pub game_idx: usize,
    pub step_info: StepInfo,
    pub legal_action_count: usize,
}

/// Configuration for creating a batch environment.
#[derive(Debug, Clone)]
pub struct BatchConfig {
    pub num_games: usize,
    pub opponent_tier: u8,
    pub opponent_tau: f64,
    pub base_seed: u64,
}

impl Default for BatchConfig {
    fn default() -> Self {
        Self {
            num_games: 64,
            opponent_tier: 2,
            opponent_tau: 0.3,
            base_seed: 42,
        }
    }
}

/// A single game slot in the batch.
pub struct GameSlot {
    pub game: MarkovGame,
    pub policy: UtilityPolicy,
    pub done: bool,
    pub total_reward: f64,
    pub steps: u32,
}

/// Batch environment: runs N independent games, optionally in parallel.
pub struct BatchEnv {
    pub slots: Vec<GameSlot>,
    pub scenario: Scenario,
    pub config: BatchConfig,
}

impl BatchEnv {
    /// Create a new batch from a scenario template.
    pub fn new(scenario: Scenario, config: BatchConfig) -> Self {
        let slots: Vec<GameSlot> = (0..config.num_games)
            .map(|i| {
                let seed = config.base_seed.wrapping_add(i as u64);
                let game = scenario.make_game(seed);
                let policy = UtilityPolicy::new(
                    config.opponent_tier,
                    config.opponent_tau,
                    seed.wrapping_add(1000),
                );
                GameSlot {
                    game,
                    policy,
                    done: false,
                    total_reward: 0.0,
                    steps: 0,
                }
            })
            .collect();

        Self {
            slots,
            scenario,
            config,
        }
    }

    /// Reset all games to initial state with new seeds.
    pub fn reset_all(&mut self, base_seed: u64) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            let seed = base_seed.wrapping_add(i as u64);
            slot.game = self.scenario.make_game(seed);
            slot.policy = UtilityPolicy::new(
                self.config.opponent_tier,
                self.config.opponent_tau,
                seed.wrapping_add(1000),
            );
            slot.done = false;
            slot.total_reward = 0.0;
            slot.steps = 0;
        }
    }

    /// Reset only completed games.
    pub fn reset_done(&mut self, base_seed: u64) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.done {
                let seed = base_seed.wrapping_add(i as u64);
                slot.game = self.scenario.make_game(seed);
                slot.policy = UtilityPolicy::new(
                    self.config.opponent_tier,
                    self.config.opponent_tau,
                    seed.wrapping_add(1000),
                );
                slot.done = false;
                slot.total_reward = 0.0;
                slot.steps = 0;
            }
        }
    }

    /// Get legal intents for a specific game.
    pub fn legal_intents(&self, game_idx: usize) -> Vec<Intent> {
        self.slots[game_idx].game.legal_intents()
    }

    /// Step a single game with a chosen action index.
    pub fn step_one(&mut self, game_idx: usize, action_idx: Option<usize>) -> StepInfo {
        let slot = &mut self.slots[game_idx];
        let intent = action_idx.map(|idx| {
            let intents = slot.game.legal_intents();
            intents.into_iter().nth(idx).unwrap_or_else(Intent::pass)
        });
        let info = slot.game.step(intent.as_ref());
        slot.done = info.done;
        slot.steps += 1;
        info
    }

    /// Step all non-done games where the AI is the decider.
    /// Uses the built-in UtilityPolicy to pick actions.
    /// Returns step results for all games that were stepped.
    pub fn step_ai_all(&mut self) -> Vec<BatchStepResult> {
        let mut results = Vec::with_capacity(self.slots.len());

        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.done {
                continue;
            }
            let intents = slot.game.legal_intents();
            if intents.is_empty() {
                continue;
            }
            let (actor, _legendary) = slot.game.current_decider();
            let actor_clone = actor.clone();
            let action_idx = slot.policy.choose(&slot.game, &actor_clone, &intents);
            let intent = action_idx.map(|idx| &intents[idx]);
            let info = slot.game.step(intent);
            let legal_count = intents.len();
            slot.done = info.done;
            slot.steps += 1;
            results.push(BatchStepResult {
                game_idx: i,
                step_info: info,
                legal_action_count: legal_count,
            });
        }

        results
    }

    /// Step all games in parallel using Rayon (requires `training` feature).
    /// Each game uses its built-in policy to select actions.
    #[cfg(feature = "training")]
    pub fn step_ai_parallel(&mut self) -> Vec<BatchStepResult> {
        self.slots
            .par_iter_mut()
            .enumerate()
            .filter_map(|(i, slot)| {
                if slot.done {
                    return None;
                }
                let intents = slot.game.legal_intents();
                if intents.is_empty() {
                    return None;
                }
                let (actor, _legendary) = slot.game.current_decider();
                let actor_clone = actor.clone();
                let action_idx = slot.policy.choose(&slot.game, &actor_clone, &intents);
                let intent = action_idx.map(|idx| &intents[idx]);
                let info = slot.game.step(intent);
                let legal_count = intents.len();
                slot.done = info.done;
                slot.steps += 1;
                Some(BatchStepResult {
                    game_idx: i,
                    step_info: info,
                    legal_action_count: legal_count,
                })
            })
            .collect()
    }

    /// Run all games to completion using their policies.
    /// Returns final step info for each game.
    pub fn rollout_all(&mut self) -> Vec<StepInfo> {
        let mut final_infos = vec![None; self.slots.len()];

        loop {
            let all_done = self.slots.iter().all(|s| s.done);
            if all_done {
                break;
            }
            for (i, slot) in self.slots.iter_mut().enumerate() {
                if slot.done {
                    continue;
                }
                let intents = slot.game.legal_intents();
                if intents.is_empty() {
                    slot.done = true;
                    continue;
                }
                let (actor, _legendary) = slot.game.current_decider();
                let actor_clone = actor.clone();
                let action_idx = slot.policy.choose(&slot.game, &actor_clone, &intents);
                let intent = action_idx.map(|idx| &intents[idx]);
                let info = slot.game.step(intent);
                slot.done = info.done;
                slot.steps += 1;
                if info.done {
                    final_infos[i] = Some(info);
                }
            }
        }

        final_infos
            .into_iter()
            .map(|o| o.unwrap_or_else(|| StepInfo {
                actor: String::new(),
                faction: String::new(),
                legendary: false,
                damage_dealt: 0,
                damage_taken: 0,
                conditions_inflicted: 0,
                resources_spent: 0,
                kills: 0,
                round: 0,
                done: true,
                winner_faction: None,
                outcomes: Vec::new(),
                opportunity_attacks: Vec::new(),
            }))
            .collect()
    }

    /// Run all games to completion in parallel (requires `training` feature).
    #[cfg(feature = "training")]
    pub fn rollout_parallel(&mut self) -> Vec<StepInfo> {
        self.slots
            .par_iter_mut()
            .map(|slot| {
                loop {
                    if slot.done {
                        break;
                    }
                    let intents = slot.game.legal_intents();
                    if intents.is_empty() {
                        slot.done = true;
                        break;
                    }
                    let (actor, _legendary) = slot.game.current_decider();
                    let actor_clone = actor.clone();
                    let action_idx = slot.policy.choose(&slot.game, &actor_clone, &intents);
                    let intent = action_idx.map(|idx| &intents[idx]);
                    let info = slot.game.step(intent);
                    slot.done = info.done;
                    slot.steps += 1;
                    if info.done {
                        return info;
                    }
                }
                StepInfo {
                    actor: String::new(),
                    faction: String::new(),
                    legendary: false,
                    damage_dealt: 0,
                    damage_taken: 0,
                    conditions_inflicted: 0,
                    resources_spent: 0,
                    kills: 0,
                    round: 0,
                    done: true,
                    winner_faction: None,
                    outcomes: Vec::new(),
                    opportunity_attacks: Vec::new(),
                }
            })
            .collect()
    }

    /// How many games are still running.
    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| !s.done).count()
    }

    /// How many games are done.
    pub fn done_count(&self) -> usize {
        self.slots.iter().filter(|s| s.done).count()
    }

    /// Get current combatants for a game (for observation building).
    pub fn combatants(&self, game_idx: usize) -> &[Combatant] {
        &self.slots[game_idx].game.combatants
    }
}
