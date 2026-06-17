//! OA-aware Dijkstra pathfinding.
//!
//! Finds shortest paths on the grid accounting for difficult terrain, blocked
//! cells, and opportunity attack threat zones. Uses BitGrid for O(1) cell
//! membership tests in the inner loop.

use std::collections::{BinaryHeap, HashMap, HashSet};
use std::cmp::Ordering;

use crate::bitgrid::BitGrid;
use crate::grid::{Cell, Grid, FEET_PER_SQUARE};

/// Result of pathfinding from a start to a destination.
#[derive(Debug, Clone)]
pub struct PathResult {
    pub cells: Vec<Cell>,
    pub real_cost: i32,       // actual feet spent
    pub provokers: Vec<String>, // CIDs of enemies whose threat zones were crossed
}

/// Entry in the Dijkstra priority queue.
#[derive(Debug, Clone)]
struct Node {
    cell: Cell,
    penalized_cost: f64,
    real_cost: i32,
}

impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        self.penalized_cost == other.penalized_cost
    }
}

impl Eq for Node {}

impl Ord for Node {
    fn cmp(&self, other: &Self) -> Ordering {
        other.penalized_cost.partial_cmp(&self.penalized_cost).unwrap_or(Ordering::Equal)
    }
}

impl PartialOrd for Node {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Threat zone: set of cells where a particular enemy can make opportunity attacks.
#[derive(Debug, Clone)]
pub struct ThreatZone {
    pub cid: String,
    pub cells: HashSet<Cell>,
}

/// Bitboard-accelerated threat zone for fast Dijkstra inner loop.
#[derive(Debug, Clone)]
pub struct BitThreatZone {
    pub cid: String,
    pub bits: BitGrid,
}

impl BitThreatZone {
    pub fn from_threat_zone(tz: &ThreatZone, width: i32, height: i32) -> Self {
        Self {
            cid: tz.cid.clone(),
            bits: BitGrid::from_set(&tz.cells, width, height),
        }
    }
}

/// Run OA-aware Dijkstra from `start` with a given `budget` (in feet).
///
/// Returns a map of reachable cells → PathResult.
/// Uses BitGrid internally for fast blocked/threat checks.
pub fn dijkstra(
    grid: &Grid,
    start: Cell,
    footprint: i32,
    budget: i32,
    blocked: &HashSet<Cell>,
    threat_zones: &[ThreatZone],
    oa_penalty: f64,
) -> HashMap<Cell, PathResult> {
    // Convert to bitboard representations for fast inner-loop checks
    let blocked_bits = BitGrid::from_set(blocked, grid.width, grid.height);
    let threat_bits: Vec<BitThreatZone> = threat_zones
        .iter()
        .map(|tz| BitThreatZone::from_threat_zone(tz, grid.width, grid.height))
        .collect();

    dijkstra_fast(grid, start, footprint, budget, &blocked_bits, &threat_bits, oa_penalty)
}

/// Core Dijkstra using bitboard-accelerated lookups.
pub fn dijkstra_fast(
    grid: &Grid,
    start: Cell,
    footprint: i32,
    budget: i32,
    blocked: &BitGrid,
    threat_zones: &[BitThreatZone],
    oa_penalty: f64,
) -> HashMap<Cell, PathResult> {
    let mut results: HashMap<Cell, PathResult> = HashMap::new();
    let mut best_cost: HashMap<Cell, f64> = HashMap::new();
    let mut heap = BinaryHeap::new();
    let mut prev: HashMap<Cell, Cell> = HashMap::new();

    // Track which threat zones the actor is in at each visited cell (as bitmask)
    // Supports up to 64 threat zones (more than enough — rarely >6 enemies)
    let mut zone_mask_at: HashMap<Cell, u64> = HashMap::new();

    // Start node
    heap.push(Node {
        cell: start,
        penalized_cost: 0.0,
        real_cost: 0,
    });
    best_cost.insert(start, 0.0);

    // Compute initial threat zone mask for start cell
    let start_mask = compute_zone_mask(start, threat_zones);
    zone_mask_at.insert(start, start_mask);

    results.insert(start, PathResult {
        cells: vec![start],
        real_cost: 0,
        provokers: Vec::new(),
    });

    while let Some(current) = heap.pop() {
        if current.penalized_cost > *best_cost.get(&current.cell).unwrap_or(&f64::INFINITY) {
            continue;
        }

        let current_mask = zone_mask_at.get(&current.cell).copied().unwrap_or(0);

        // Explore 8 neighbors
        for &(dx, dy) in &[(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)] {
            let next = (current.cell.0 + dx, current.cell.1 + dy);

            // Check all cells this footprint would occupy at `next`
            if !can_occupy_fast(grid, next, footprint, blocked) {
                continue;
            }

            // Movement cost
            let is_difficult = is_footprint_difficult(grid, next, footprint);
            let move_cost = if is_difficult {
                FEET_PER_SQUARE * 2
            } else {
                FEET_PER_SQUARE
            };
            let new_real_cost = current.real_cost + move_cost;

            if new_real_cost > budget {
                continue;
            }

            // OA penalty: check if leaving any threat zone
            let next_mask = compute_zone_mask(next, threat_zones);
            // Zones we were in but are no longer in → provokes OA
            let leaving = current_mask & !next_mask;
            let new_oa_count = leaving.count_ones() as f64;
            // All zones ever entered along this path
            let cumulative_mask = current_mask | next_mask;

            let new_penalized = current.penalized_cost + move_cost as f64 + new_oa_count * oa_penalty;

            if new_penalized < *best_cost.get(&next).unwrap_or(&f64::INFINITY) {
                best_cost.insert(next, new_penalized);
                prev.insert(next, current.cell);
                zone_mask_at.insert(next, cumulative_mask);

                heap.push(Node {
                    cell: next,
                    penalized_cost: new_penalized,
                    real_cost: new_real_cost,
                });

                // Reconstruct path
                let mut path = Vec::new();
                let mut c = next;
                loop {
                    path.push(c);
                    if c == start {
                        break;
                    }
                    match prev.get(&c) {
                        Some(&p) => c = p,
                        None => break,
                    }
                }
                path.reverse();

                // Collect provokers: zones we left at any point along the path
                let provokers = mask_to_provokers(cumulative_mask & !next_mask | (leaving), threat_zones);

                results.insert(next, PathResult {
                    cells: path,
                    real_cost: new_real_cost,
                    provokers,
                });
            }
        }
    }

    results
}

/// Compute a bitmask of which threat zones contain the given cell.
#[inline]
fn compute_zone_mask(cell: Cell, threat_zones: &[BitThreatZone]) -> u64 {
    let mut mask = 0u64;
    for (i, tz) in threat_zones.iter().enumerate() {
        if tz.bits.contains_cell(cell) {
            mask |= 1u64 << i;
        }
    }
    mask
}

/// Convert a zone bitmask back to provoker CID list.
fn mask_to_provokers(mask: u64, threat_zones: &[BitThreatZone]) -> Vec<String> {
    let mut provokers = Vec::new();
    let mut m = mask;
    while m != 0 {
        let i = m.trailing_zeros() as usize;
        if i < threat_zones.len() {
            provokers.push(threat_zones[i].cid.clone());
        }
        m &= m - 1;
    }
    provokers
}

/// Check if a creature with the given footprint can occupy the anchor cell.
/// Uses BitGrid for O(1) blocked checks.
#[inline]
fn can_occupy_fast(grid: &Grid, anchor: Cell, footprint: i32, blocked: &BitGrid) -> bool {
    for dx in 0..footprint {
        for dy in 0..footprint {
            let cell = (anchor.0 + dx, anchor.1 + dy);
            if !grid.passable(cell) || blocked.contains_cell(cell) {
                return false;
            }
        }
    }
    true
}

/// Check if a creature with the given footprint can occupy the anchor cell (HashSet version).
pub fn can_occupy(grid: &Grid, anchor: Cell, footprint: i32, blocked: &HashSet<Cell>) -> bool {
    for dx in 0..footprint {
        for dy in 0..footprint {
            let cell = (anchor.0 + dx, anchor.1 + dy);
            if !grid.passable(cell) || blocked.contains(&cell) {
                return false;
            }
        }
    }
    true
}

/// Check if any cell in the footprint at anchor is difficult terrain.
fn is_footprint_difficult(grid: &Grid, anchor: Cell, footprint: i32) -> bool {
    for dx in 0..footprint {
        for dy in 0..footprint {
            if grid.difficult((anchor.0 + dx, anchor.1 + dy)) {
                return true;
            }
        }
    }
    false
}

/// Compute threat zone cells for a creature at `position` with `reach` (in feet).
pub fn compute_threat_zone(position: Cell, footprint: i32, reach: i32) -> HashSet<Cell> {
    let reach_squares = reach / FEET_PER_SQUARE;
    let mut zone = HashSet::new();

    for dx in 0..footprint {
        for dy in 0..footprint {
            let occ = (position.0 + dx, position.1 + dy);
            for tx in (occ.0 - reach_squares)..=(occ.0 + reach_squares) {
                for ty in (occ.1 - reach_squares)..=(occ.1 + reach_squares) {
                    let dist = (tx - occ.0).abs().max((ty - occ.1).abs());
                    if dist <= reach_squares && dist > 0 {
                        zone.insert((tx, ty));
                    }
                }
            }
        }
    }

    // Remove cells the creature itself occupies
    for dx in 0..footprint {
        for dy in 0..footprint {
            zone.remove(&(position.0 + dx, position.1 + dy));
        }
    }

    zone
}

/// Compute threat zone directly as a BitGrid (faster for Dijkstra integration).
pub fn compute_threat_zone_bits(position: Cell, footprint: i32, reach: i32, width: i32, height: i32) -> BitGrid {
    let reach_squares = reach / FEET_PER_SQUARE;
    let mut zone = BitGrid::new(width, height);

    for dx in 0..footprint {
        for dy in 0..footprint {
            let occ = (position.0 + dx, position.1 + dy);
            for tx in (occ.0 - reach_squares)..=(occ.0 + reach_squares) {
                for ty in (occ.1 - reach_squares)..=(occ.1 + reach_squares) {
                    let dist = (tx - occ.0).abs().max((ty - occ.1).abs());
                    if dist <= reach_squares && dist > 0 {
                        zone.set(tx, ty);
                    }
                }
            }
        }
    }

    // Remove cells the creature itself occupies
    for dx in 0..footprint {
        for dy in 0..footprint {
            zone.clear(position.0 + dx, position.1 + dy);
        }
    }

    zone
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_threat_zone_medium_creature() {
        let zone = compute_threat_zone((5, 5), 1, 5);
        assert!(zone.contains(&(4, 4)));
        assert!(zone.contains(&(5, 4)));
        assert!(zone.contains(&(6, 6)));
        assert!(!zone.contains(&(5, 5)));
        assert!(!zone.contains(&(7, 7)));
        assert_eq!(zone.len(), 8);
    }

    #[test]
    fn test_threat_zone_bits() {
        let zone = compute_threat_zone_bits((5, 5), 1, 5, 20, 20);
        assert!(zone.contains(4, 4));
        assert!(zone.contains(5, 4));
        assert!(zone.contains(6, 6));
        assert!(!zone.contains(5, 5));
        assert!(!zone.contains(7, 7));
        assert_eq!(zone.count(), 8);
    }

    #[test]
    fn test_threat_zone_reach_10() {
        let zone = compute_threat_zone((5, 5), 1, 10);
        assert!(zone.contains(&(3, 3)));
        assert!(zone.contains(&(7, 7)));
        assert!(!zone.contains(&(5, 5)));
    }

    #[test]
    fn test_simple_path() {
        let grid = Grid::new(10, 10);
        let blocked = HashSet::new();
        let results = dijkstra(&grid, (0, 0), 1, 30, &blocked, &[], 4.0);
        assert!(results.contains_key(&(6, 0)));
        assert!(!results.contains_key(&(7, 0)));
    }

    #[test]
    fn test_path_blocked() {
        let mut grid = Grid::new(10, 10);
        grid.set_terrain((1, 0), crate::grid::Terrain::Wall);
        let blocked = HashSet::new();
        let results = dijkstra(&grid, (0, 0), 1, 30, &blocked, &[], 4.0);
        assert!(!results.contains_key(&(1, 0)));
        assert!(results.contains_key(&(2, 0)));
    }

    #[test]
    fn test_dijkstra_with_threat_zones() {
        let grid = Grid::new(10, 10);
        let blocked = HashSet::new();
        // Enemy at (3,0) with 5ft reach
        let tz = ThreatZone {
            cid: "enemy1".to_string(),
            cells: compute_threat_zone((3, 0), 1, 5),
        };
        let results = dijkstra(&grid, (0, 0), 1, 30, &blocked, &[tz], 20.0);
        // Path to (5,0) should exist but be penalized (goes through threat zone)
        assert!(results.contains_key(&(5, 0)));
        // Path that goes around should have no provokers
        if let Some(path) = results.get(&(0, 2)) {
            assert!(path.provokers.is_empty());
        }
    }
}
