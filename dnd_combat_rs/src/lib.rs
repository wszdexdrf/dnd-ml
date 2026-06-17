//! D&D 5e grid combat engine.
//!
//! A deterministic, fully-serializable turn-based combat engine ported from
//! the Python `grid_env` package. The engine is reward-agnostic: `step` returns
//! raw quantities (damage, kills, conditions, resources spent) and the consumer
//! decides how to score them.

pub mod actions;
pub mod arena;
pub mod batch;
pub mod bitgrid;
pub mod combatant;
pub mod compiler;
pub mod conditions;
pub mod dice;
pub mod game;
pub mod grid;
pub mod opponents;
pub mod pathfinding;
#[cfg(feature = "python")]
pub mod python;
pub mod resolver;
pub mod scenario;

pub use combatant::Combatant;
pub use game::{MarkovGame, StepInfo};
pub use grid::{Cell, Grid, Terrain};
pub use scenario::Scenario;

/// Configuration for the environment wrapper.
#[derive(Debug, Clone)]
pub struct EnvConfig {
    pub agent_faction: Option<String>,
    pub opponent_tier: u8,
    pub opponent_tau: f64,
    pub seed: u64,
}

impl Default for EnvConfig {
    fn default() -> Self {
        Self {
            agent_faction: None,
            opponent_tier: 2,
            opponent_tau: 0.3,
            seed: 0,
        }
    }
}
