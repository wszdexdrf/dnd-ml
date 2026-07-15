//! Pre-allocated arena for per-step allocations.
//!
//! Holds reusable buffers that are cleared (not deallocated) between steps,
//! avoiding repeated heap allocation in the hot simulation loop.

use std::collections::{HashMap, HashSet};

use crate::bitgrid::BitGrid;
use crate::grid::Cell;
use crate::pathfinding::{BitThreatZone, PathResult};

/// Reusable buffers for one step of the game loop.
/// Call `clear()` at the start of each step to reuse without reallocating.
#[derive(Clone)]
pub struct StepArena {
    // Dijkstra buffers
    pub best_cost: HashMap<Cell, f64>,
    pub prev: HashMap<Cell, Cell>,
    pub zone_mask_at: HashMap<Cell, u64>,
    pub reach_map: HashMap<Cell, PathResult>,

    // Intent generation buffers
    pub blocked: HashSet<Cell>,
    pub blocked_bits: BitGrid,
    pub threat_zones: Vec<BitThreatZone>,
    pub enemies: Vec<usize>,

    // Scratch vectors
    pub path_scratch: Vec<Cell>,
    pub cells_scratch: Vec<Cell>,
}

impl StepArena {
    pub fn new(width: i32, height: i32) -> Self {
        Self {
            best_cost: HashMap::with_capacity(256),
            prev: HashMap::with_capacity(256),
            zone_mask_at: HashMap::with_capacity(256),
            reach_map: HashMap::with_capacity(128),
            blocked: HashSet::with_capacity(64),
            blocked_bits: BitGrid::new(width, height),
            threat_zones: Vec::with_capacity(8),
            enemies: Vec::with_capacity(8),
            path_scratch: Vec::with_capacity(32),
            cells_scratch: Vec::with_capacity(16),
        }
    }

    /// Clear all buffers without freeing memory.
    pub fn clear(&mut self) {
        self.best_cost.clear();
        self.prev.clear();
        self.zone_mask_at.clear();
        self.reach_map.clear();
        self.blocked.clear();
        self.blocked_bits.clear_all();
        self.threat_zones.clear();
        self.enemies.clear();
        self.path_scratch.clear();
        self.cells_scratch.clear();
    }
}

impl Default for StepArena {
    fn default() -> Self {
        Self::new(24, 24)
    }
}
