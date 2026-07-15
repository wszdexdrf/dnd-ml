//! Python bindings via PyO3.
//!
//! Exposes CombatEnv as a Python class that can serve as a drop-in replacement
//! for the grid_env Python environment. Import as `import dnd_combat`.

#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyDict;

#[cfg(feature = "python")]
use crate::actions::{Intent, IntentKind};
#[cfg(feature = "python")]
use crate::game::MarkovGame;
#[cfg(feature = "python")]
use crate::opponents::UtilityPolicy;
#[cfg(feature = "python")]
use crate::scenario::{Scenario, generate_scenario};

/// Python-visible combat environment.
#[cfg(feature = "python")]
#[pyclass]
pub struct CombatEnv {
    game: MarkovGame,
    scenario: Scenario,
    policy: UtilityPolicy,
    agent_faction: String,
    cached_intents: Vec<Intent>,
}

#[cfg(feature = "python")]
#[pymethods]
impl CombatEnv {
    /// Create a new environment from a JSON scenario definition.
    ///
    /// Args:
    ///     boss_json: 5etools monster JSON for the boss (as string or dict)
    ///     party_jsons: list of 5etools monster JSONs for party members
    ///     seed: random seed
    ///     agent_faction: "party" or "monster" — which faction the agent controls
    ///     opponent_tier: AI difficulty (0-4)
    ///     opponent_tau: softmax temperature for AI
    ///     grid_width: battlefield width
    ///     grid_height: battlefield height
    ///     randomize_resources: whether to randomize starting resources
    ///     n_terrain: number of terrain features to scatter
    #[new]
    #[pyo3(signature = (boss_json, party_jsons, seed=42, agent_faction="party", opponent_tier=2, opponent_tau=0.3, grid_width=24, grid_height=24, randomize_resources=false, n_terrain=8))]
    fn new(
        boss_json: &str,
        party_jsons: Vec<String>,
        seed: u64,
        agent_faction: &str,
        opponent_tier: u8,
        opponent_tau: f64,
        grid_width: i32,
        grid_height: i32,
        randomize_resources: bool,
        n_terrain: i32,
    ) -> PyResult<Self> {
        let boss: serde_json::Value = serde_json::from_str(boss_json)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Invalid boss JSON: {}", e)))?;
        let party: Vec<serde_json::Value> = party_jsons
            .iter()
            .map(|s| serde_json::from_str(s))
            .collect::<Result<_, _>>()
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Invalid party JSON: {}", e)))?;

        let scenario = generate_scenario(
            &boss,
            &party,
            seed,
            grid_width,
            grid_height,
            randomize_resources,
            n_terrain,
        )
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Failed to generate scenario"))?;

        let game = scenario.make_game(seed);
        let policy = UtilityPolicy::new(opponent_tier, opponent_tau, seed.wrapping_add(999));

        Ok(Self {
            game,
            scenario,
            policy,
            agent_faction: agent_faction.to_string(),
            cached_intents: Vec::new(),
        })
    }

    /// Reset the environment with a new seed.
    fn reset(&mut self, seed: u64) -> PyResult<()> {
        self.game = self.scenario.make_game(seed);
        self.cached_intents.clear();
        Ok(())
    }

    /// Get legal actions as a list of (index, label, annotation, kind) tuples.
    fn legal_actions(&mut self) -> Vec<(usize, String, String, String)> {
        self.cached_intents = self.game.legal_intents();
        self.cached_intents
            .iter()
            .enumerate()
            .map(|(i, intent)| {
                let kind = match intent.kind {
                    IntentKind::Attack => "attack",
                    IntentKind::Area => "area",
                    IntentKind::Move => "move",
                    IntentKind::Pass => "pass",
                };
                (i, intent.label.clone(), intent.annotation.clone(), kind.to_string())
            })
            .collect()
    }

    /// Step the environment with the given action index.
    /// Returns a dict with step info.
    fn step<'a>(&mut self, py: Python<'a>, action_idx: usize) -> PyResult<Bound<'a, PyAny>> {
        if self.cached_intents.is_empty() {
            self.cached_intents = self.game.legal_intents();
        }
        let intent = self.cached_intents.get(action_idx).cloned();
        let info = self.game.step(intent.as_ref());
        self.cached_intents.clear();

        let dict = PyDict::new(py);
        dict.set_item("actor", &info.actor)?;
        dict.set_item("faction", &info.faction)?;
        dict.set_item("legendary", info.legendary)?;
        dict.set_item("damage_dealt", info.damage_dealt)?;
        dict.set_item("damage_taken", info.damage_taken)?;
        dict.set_item("conditions_inflicted", info.conditions_inflicted)?;
        dict.set_item("resources_spent", info.resources_spent)?;
        dict.set_item("kills", info.kills)?;
        dict.set_item("round", info.round)?;
        dict.set_item("done", info.done)?;
        dict.set_item("winner_faction", info.winner_faction)?;
        Ok(dict.into_any())
    }

    /// Step with AI policy (for the opponent's turn).
    /// Automatically selects an action using the built-in policy.
    fn step_ai<'a>(&mut self, py: Python<'a>) -> PyResult<Bound<'a, PyAny>> {
        let intents = self.game.legal_intents();
        if intents.is_empty() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("No legal actions"));
        }
        let (actor, _legendary) = self.game.current_decider();
        let actor_clone = actor.clone();
        let action_idx = self.policy.choose(&self.game, &actor_clone, &intents);
        let intent = action_idx.map(|idx| &intents[idx]);
        let info = self.game.step(intent);
        self.cached_intents.clear();

        let dict = PyDict::new(py);
        dict.set_item("actor", &info.actor)?;
        dict.set_item("faction", &info.faction)?;
        dict.set_item("legendary", info.legendary)?;
        dict.set_item("damage_dealt", info.damage_dealt)?;
        dict.set_item("damage_taken", info.damage_taken)?;
        dict.set_item("conditions_inflicted", info.conditions_inflicted)?;
        dict.set_item("resources_spent", info.resources_spent)?;
        dict.set_item("kills", info.kills)?;
        dict.set_item("round", info.round)?;
        dict.set_item("done", info.done)?;
        dict.set_item("winner_faction", info.winner_faction)?;
        Ok(dict.into_any())
    }

    /// Check if the current decider is controlled by the agent.
    fn is_agent_turn(&self) -> bool {
        let (actor, _) = self.game.current_decider();
        actor.faction == self.agent_faction
    }

    /// Check if the game is over.
    fn is_done(&self) -> bool {
        self.game.is_over()
    }

    /// Get the winning faction (None if game not over).
    fn winner(&self) -> Option<String> {
        self.game.winner_faction().map(|s| s.to_string())
    }

    /// Get current round number.
    fn round(&self) -> u32 {
        self.game.round_number
    }

    /// Get a snapshot of all combatants as a list of dicts.
    fn combatants<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut items: Vec<Bound<'py, PyAny>> = Vec::new();
        for c in &self.game.combatants {
            let dict = PyDict::new(py);
            dict.set_item("cid", &c.cid)?;
            dict.set_item("name", &c.name)?;
            dict.set_item("faction", &c.faction)?;
            dict.set_item("current_hp", c.current_hp)?;
            dict.set_item("max_hp", c.max_hp)?;
            dict.set_item("ac", c.ac)?;
            dict.set_item("position", (c.position.0, c.position.1))?;
            dict.set_item("alive", c.is_alive())?;
            dict.set_item("speed", c.speed)?;
            dict.set_item("size", &c.size)?;
            items.push(dict.into_any());
        }
        Ok(pyo3::types::PyList::new(py, &items)?.into_any())
    }

    /// Get the current actor's CID and whether it's a legendary action.
    fn current_decider(&self) -> (String, bool) {
        let (actor, legendary) = self.game.current_decider();
        (actor.cid.clone(), legendary)
    }

    /// Run the game to completion with both sides using AI policy.
    /// Returns the winner faction.
    fn rollout(&mut self) -> Option<String> {
        while !self.game.is_over() {
            let intents = self.game.legal_intents();
            if intents.is_empty() {
                break;
            }
            let (actor, _legendary) = self.game.current_decider();
            let actor_clone = actor.clone();
            let action_idx = self.policy.choose(&self.game, &actor_clone, &intents);
            let intent = action_idx.map(|idx| &intents[idx]);
            self.game.step(intent);
        }
        self.game.winner_faction().map(|s| s.to_string())
    }

    /// Return the full combat log as a list of outcome dicts.
    ///
    /// Each dict has: attacker, target, action, kind, landed, crit,
    /// damage, damage_type, condition_applied, concentration_broken,
    /// used_legendary_resistance.
    ///
    /// The log accumulates across the entire episode; call clear_history()
    /// after reset() if you want per-episode isolation.
    fn history<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut items: Vec<Bound<'py, PyAny>> = Vec::new();
        for outcome in &self.game.log {
            let d = PyDict::new(py);
            d.set_item("attacker", &outcome.attacker)?;
            d.set_item("target", &outcome.target)?;
            d.set_item("action", &outcome.action)?;
            d.set_item("kind", &outcome.kind)?;
            d.set_item("landed", outcome.landed)?;
            d.set_item("crit", outcome.crit)?;
            d.set_item("damage", outcome.damage)?;
            d.set_item("damage_type", &outcome.damage_type)?;
            d.set_item("condition_applied", &outcome.condition_applied)?;
            d.set_item("concentration_broken", outcome.concentration_broken)?;
            d.set_item("used_legendary_resistance", outcome.used_legendary_resistance)?;
            items.push(d.into_any());
        }
        Ok(pyo3::types::PyList::new(py, &items)?.into_any())
    }

    /// Clear the combat log (call after reset() for per-episode isolation).
    fn clear_history(&mut self) {
        self.game.log.clear();
    }

    /// Return a deep clone of this environment at its current state.
    /// The clone shares no state with the original — safe to step independently.
    fn clone_env(&self) -> CombatEnv {
        CombatEnv {
            game: self.game.clone(),
            scenario: self.scenario.clone(),
            policy: self.policy.clone(),
            agent_faction: self.agent_faction.clone(),
            cached_intents: self.cached_intents.clone(),
        }
    }
}

/// Batch environment for parallel training (Python-visible).
#[cfg(feature = "python")]
#[pyclass]
pub struct BatchCombatEnv {
    inner: crate::batch::BatchEnv,
}

#[cfg(feature = "python")]
#[pymethods]
impl BatchCombatEnv {
    /// Create a batch of N games from a scenario.
    #[new]
    #[pyo3(signature = (boss_json, party_jsons, num_games=64, seed=42, opponent_tier=2, opponent_tau=0.3, grid_width=24, grid_height=24, n_terrain=8))]
    fn new(
        boss_json: &str,
        party_jsons: Vec<String>,
        num_games: usize,
        seed: u64,
        opponent_tier: u8,
        opponent_tau: f64,
        grid_width: i32,
        grid_height: i32,
        n_terrain: i32,
    ) -> PyResult<Self> {
        let boss: serde_json::Value = serde_json::from_str(boss_json)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Invalid boss JSON: {}", e)))?;
        let party: Vec<serde_json::Value> = party_jsons
            .iter()
            .map(|s| serde_json::from_str(s))
            .collect::<Result<_, _>>()
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Invalid party JSON: {}", e)))?;

        let scenario = generate_scenario(&boss, &party, seed, grid_width, grid_height, false, n_terrain)
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Failed to generate scenario"))?;

        let config = crate::batch::BatchConfig {
            num_games,
            opponent_tier,
            opponent_tau,
            base_seed: seed,
        };

        Ok(Self {
            inner: crate::batch::BatchEnv::new(scenario, config),
        })
    }

    /// Reset all games with a new base seed.
    fn reset_all(&mut self, seed: u64) {
        self.inner.reset_all(seed);
    }

    /// Step all active games using AI policy. Returns list of (game_idx, done, winner).
    fn step_all(&mut self) -> Vec<(usize, bool, Option<String>)> {
        let results = self.inner.step_ai_all();
        results
            .into_iter()
            .map(|r| (r.game_idx, r.step_info.done, r.step_info.winner_faction))
            .collect()
    }

    /// Run all games to completion. Returns list of winner factions.
    fn rollout_all(&mut self) -> Vec<Option<String>> {
        let results = self.inner.rollout_all();
        results.into_iter().map(|r| r.winner_faction).collect()
    }

    /// Run all games to completion in parallel (requires training feature).
    #[cfg(feature = "training")]
    fn rollout_parallel(&mut self) -> Vec<Option<String>> {
        let results = self.inner.rollout_parallel();
        results.into_iter().map(|r| r.winner_faction).collect()
    }

    /// Number of active (non-done) games.
    fn active_count(&self) -> usize {
        self.inner.active_count()
    }

    /// Number of completed games.
    fn done_count(&self) -> usize {
        self.inner.done_count()
    }
}

/// Python module definition.
#[cfg(feature = "python")]
#[pymodule]
fn dnd_combat(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CombatEnv>()?;
    m.add_class::<BatchCombatEnv>()?;
    Ok(())
}
