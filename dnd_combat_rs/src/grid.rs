//! The 2D battle grid.
//!
//! 5-ft squares on integer coordinates. Square (x, y) occupies the unit cell
//! [x, x+1] x [y, y+1]; its center is (x+0.5, y+0.5). Per-tile flags drive
//! movement and line-of-sight. Fully serializable.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// A grid cell coordinate.
pub type Cell = (i32, i32);

pub const FEET_PER_SQUARE: i32 = 5;

/// Named tile presets for convenient scenario authoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Terrain {
    Open,
    Difficult,
    Wall,
    Obstacle,
    Hazard,
}

/// Per-tile flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tile {
    pub passable: bool,
    pub difficult: bool,
    pub blocks_movement: bool,
    pub blocks_los: bool,
    pub hazard: bool,
}

impl Default for Tile {
    fn default() -> Self {
        Self {
            passable: true,
            difficult: false,
            blocks_movement: false,
            blocks_los: false,
            hazard: false,
        }
    }
}

impl Tile {
    pub fn from_terrain(terrain: Terrain) -> Self {
        match terrain {
            Terrain::Open => Self::default(),
            Terrain::Difficult => Self {
                difficult: true,
                ..Self::default()
            },
            Terrain::Wall => Self {
                passable: false,
                blocks_movement: true,
                blocks_los: true,
                ..Self::default()
            },
            Terrain::Obstacle => Self {
                passable: false,
                blocks_movement: true,
                blocks_los: true,
                ..Self::default()
            },
            Terrain::Hazard => Self {
                difficult: true,
                hazard: true,
                ..Self::default()
            },
        }
    }
}

/// Cover grades per the DMG corner-rule approximation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum Cover {
    None = 0,
    Half = 2,
    ThreeQuarters = 5,
    Total = 99,
}

impl Cover {
    pub fn ac_bonus(self) -> i32 {
        match self {
            Cover::None => 0,
            Cover::Half => 2,
            Cover::ThreeQuarters => 5,
            Cover::Total => 99,
        }
    }
}

/// Chebyshev distance in feet (5e simplified diagonal movement).
pub fn chebyshev(a: Cell, b: Cell) -> i32 {
    let dx = (a.0 - b.0).abs();
    let dy = (a.1 - b.1).abs();
    dx.max(dy) * FEET_PER_SQUARE
}

/// A rectangular battlefield. Non-OPEN tiles are stored sparsely.
#[derive(Debug, Clone)]
pub struct Grid {
    pub width: i32,
    pub height: i32,
    tiles: HashMap<Cell, Tile>,
    los_blockers: HashSet<Cell>,
    los_cache: HashMap<(Cell, Cell), bool>,
    cover_cache: HashMap<(Cell, Cell), Cover>,
}

impl Grid {
    pub fn new(width: i32, height: i32) -> Self {
        Self {
            width,
            height,
            tiles: HashMap::new(),
            los_blockers: HashSet::new(),
            los_cache: HashMap::new(),
            cover_cache: HashMap::new(),
        }
    }

    // -- construction ---------------------------------------------------------

    pub fn set_terrain(&mut self, cell: Cell, terrain: Terrain) {
        self.store_tile(cell, Tile::from_terrain(terrain));
    }

    pub fn set_tile(&mut self, cell: Cell, tile: Tile) {
        self.store_tile(cell, tile);
    }

    fn store_tile(&mut self, cell: Cell, tile: Tile) {
        if tile == Tile::default() {
            self.tiles.remove(&cell);
            self.los_blockers.remove(&cell);
        } else {
            if tile.blocks_los {
                self.los_blockers.insert(cell);
            } else {
                self.los_blockers.remove(&cell);
            }
            self.tiles.insert(cell, tile);
        }
        self.invalidate_cache();
    }

    fn invalidate_cache(&mut self) {
        self.los_cache.clear();
        self.cover_cache.clear();
    }

    pub fn fill_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, terrain: Terrain) {
        for x in x0..=x1 {
            for y in y0..=y1 {
                self.set_terrain((x, y), terrain);
            }
        }
    }

    // -- queries --------------------------------------------------------------

    pub fn tile(&self, cell: Cell) -> Tile {
        self.tiles.get(&cell).copied().unwrap_or_default()
    }

    /// Iterate over all non-open tiles (sparse storage).
    pub fn non_open_tiles(&self) -> impl Iterator<Item = (&Cell, &Tile)> {
        self.tiles.iter()
    }

    pub fn in_bounds(&self, cell: Cell) -> bool {
        cell.0 >= 0 && cell.0 < self.width && cell.1 >= 0 && cell.1 < self.height
    }

    pub fn passable(&self, cell: Cell) -> bool {
        self.in_bounds(cell) && self.tile(cell).passable
    }

    pub fn difficult(&self, cell: Cell) -> bool {
        self.tile(cell).difficult
    }

    pub fn hazard(&self, cell: Cell) -> bool {
        self.tile(cell).hazard
    }

    pub fn blocks_los(&self, cell: Cell) -> bool {
        self.los_blockers.contains(&cell)
    }

    // -- line of sight & cover ------------------------------------------------

    /// True if no LoS-blocking tile lies strictly between the centers of a and b.
    pub fn has_line_of_sight(&mut self, a: Cell, b: Cell) -> bool {
        if a == b {
            return true;
        }
        if let Some(&cached) = self.los_cache.get(&(a, b)) {
            return cached;
        }
        let result = self.compute_los(a, b);
        self.los_cache.insert((a, b), result);
        self.los_cache.insert((b, a), result);
        result
    }

    fn compute_los(&self, a: Cell, b: Cell) -> bool {
        let center_a = (a.0 as f64 + 0.5, a.1 as f64 + 0.5);
        let center_b = (b.0 as f64 + 0.5, b.1 as f64 + 0.5);
        for cell in segment_cells(center_a, center_b) {
            if cell == a || cell == b {
                continue;
            }
            if self.los_blockers.contains(&cell) {
                return false;
            }
        }
        true
    }

    /// DMG corner-rule cover: trace 16 attacker-corner → target-corner rays.
    pub fn cover_between(&mut self, attacker: Cell, target: Cell) -> Cover {
        if attacker == target {
            return Cover::None;
        }
        if let Some(&cached) = self.cover_cache.get(&(attacker, target)) {
            return cached;
        }
        let result = self.compute_cover(attacker, target);
        self.cover_cache.insert((attacker, target), result);
        result
    }

    fn compute_cover(&self, attacker: Cell, target: Cell) -> Cover {
        let a_corners = [
            (attacker.0 as f64, attacker.1 as f64),
            (attacker.0 as f64 + 1.0, attacker.1 as f64),
            (attacker.0 as f64, attacker.1 as f64 + 1.0),
            (attacker.0 as f64 + 1.0, attacker.1 as f64 + 1.0),
        ];
        let t_corners = [
            (target.0 as f64, target.1 as f64),
            (target.0 as f64 + 1.0, target.1 as f64),
            (target.0 as f64, target.1 as f64 + 1.0),
            (target.0 as f64 + 1.0, target.1 as f64 + 1.0),
        ];

        let mut blocked = 0;
        for src in &a_corners {
            for dst in &t_corners {
                for cell in segment_cells(*src, *dst) {
                    if cell == attacker || cell == target {
                        continue;
                    }
                    if self.los_blockers.contains(&cell) {
                        blocked += 1;
                        break;
                    }
                }
            }
        }

        match blocked {
            0 => Cover::None,
            1..=8 => Cover::Half,
            16 => Cover::Total,
            _ => Cover::ThreeQuarters,
        }
    }

    // -- serialization --------------------------------------------------------

    pub fn to_dict(&self) -> GridData {
        let mut tiles = Vec::new();
        let mut sorted_cells: Vec<_> = self.tiles.keys().collect();
        sorted_cells.sort();
        for &cell in &sorted_cells {
            let t = self.tiles[cell];
            tiles.push(TileData {
                cell: [cell.0, cell.1],
                passable: t.passable,
                difficult: t.difficult,
                blocks_movement: t.blocks_movement,
                blocks_los: t.blocks_los,
                hazard: t.hazard,
            });
        }
        GridData {
            width: self.width,
            height: self.height,
            tiles,
        }
    }

    pub fn from_dict(data: &GridData) -> Self {
        let mut grid = Self::new(data.width, data.height);
        for entry in &data.tiles {
            let cell = (entry.cell[0], entry.cell[1]);
            let tile = Tile {
                passable: entry.passable,
                difficult: entry.difficult,
                blocks_movement: entry.blocks_movement,
                blocks_los: entry.blocks_los,
                hazard: entry.hazard,
            };
            grid.tiles.insert(cell, tile);
            if tile.blocks_los {
                grid.los_blockers.insert(cell);
            }
        }
        grid
    }

    pub fn copy(&self) -> Self {
        Self {
            width: self.width,
            height: self.height,
            tiles: self.tiles.clone(),
            los_blockers: self.los_blockers.clone(),
            los_cache: HashMap::new(),
            cover_cache: HashMap::new(),
        }
    }
}

/// Serialization format for Grid.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridData {
    pub width: i32,
    pub height: i32,
    pub tiles: Vec<TileData>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TileData {
    pub cell: [i32; 2],
    pub passable: bool,
    pub difficult: bool,
    pub blocks_movement: bool,
    pub blocks_los: bool,
    pub hazard: bool,
}

/// Amanatides & Woo grid traversal: integer cells a segment crosses,
/// from p0 to p1 inclusive of both endpoint cells.
pub fn segment_cells(p0: (f64, f64), p1: (f64, f64)) -> Vec<Cell> {
    let (x0, y0) = p0;
    let (x1, y1) = p1;
    let mut cx = x0.floor() as i32;
    let mut cy = y0.floor() as i32;
    let end_cx = x1.floor() as i32;
    let end_cy = y1.floor() as i32;
    let dx = x1 - x0;
    let dy = y1 - y0;

    let step_x: i32 = if dx > 0.0 { 1 } else { -1 };
    let step_y: i32 = if dy > 0.0 { 1 } else { -1 };

    let mut cells: Vec<Cell> = vec![(cx, cy)];

    let mut t_max_x = if dx != 0.0 {
        let next_x = cx + if dx > 0.0 { 1 } else { 0 };
        (next_x as f64 - x0) / dx
    } else {
        f64::INFINITY
    };
    let t_delta_x = if dx != 0.0 {
        (1.0 / dx).abs()
    } else {
        f64::INFINITY
    };

    let mut t_max_y = if dy != 0.0 {
        let next_y = cy + if dy > 0.0 { 1 } else { 0 };
        (next_y as f64 - y0) / dy
    } else {
        f64::INFINITY
    };
    let t_delta_y = if dy != 0.0 {
        (1.0 / dy).abs()
    } else {
        f64::INFINITY
    };

    let max_steps = (end_cx - cx).abs() + (end_cy - cy).abs() + 2;
    let mut guard = 0;

    while (cx, cy) != (end_cx, end_cy) && guard <= max_steps {
        guard += 1;
        if t_max_x < t_max_y {
            t_max_x += t_delta_x;
            cx += step_x;
        } else if t_max_y < t_max_x {
            t_max_y += t_delta_y;
            cy += step_y;
        } else {
            // exact diagonal crossing
            t_max_x += t_delta_x;
            t_max_y += t_delta_y;
            cx += step_x;
            cy += step_y;
        }
        cells.push((cx, cy));
    }
    cells
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chebyshev() {
        assert_eq!(chebyshev((0, 0), (3, 4)), 20); // max(3,4)*5 = 20
        assert_eq!(chebyshev((0, 0), (0, 0)), 0);
        assert_eq!(chebyshev((1, 1), (4, 1)), 15);
    }

    #[test]
    fn test_passable() {
        let mut grid = Grid::new(10, 10);
        assert!(grid.passable((5, 5)));
        grid.set_terrain((5, 5), Terrain::Wall);
        assert!(!grid.passable((5, 5)));
        assert!(!grid.passable((-1, 0))); // out of bounds
    }

    #[test]
    fn test_los_clear() {
        let mut grid = Grid::new(10, 10);
        assert!(grid.has_line_of_sight((0, 0), (5, 5)));
    }

    #[test]
    fn test_los_blocked_by_wall() {
        let mut grid = Grid::new(10, 10);
        grid.set_terrain((3, 3), Terrain::Wall);
        assert!(!grid.has_line_of_sight((0, 0), (5, 5)));
    }

    #[test]
    fn test_los_symmetric() {
        let mut grid = Grid::new(10, 10);
        grid.set_terrain((3, 3), Terrain::Wall);
        let los_ab = grid.has_line_of_sight((0, 0), (5, 5));
        let los_ba = grid.has_line_of_sight((5, 5), (0, 0));
        assert_eq!(los_ab, los_ba);
    }

    #[test]
    fn test_cover_none_in_open() {
        let mut grid = Grid::new(10, 10);
        assert_eq!(grid.cover_between((0, 0), (3, 0)), Cover::None);
    }

    #[test]
    fn test_cover_with_wall() {
        let mut grid = Grid::new(10, 10);
        grid.set_terrain((2, 0), Terrain::Wall);
        let cover = grid.cover_between((0, 0), (3, 0));
        assert!(cover >= Cover::Half);
    }

    #[test]
    fn test_serialization_roundtrip() {
        let mut grid = Grid::new(24, 24);
        grid.set_terrain((5, 5), Terrain::Wall);
        grid.set_terrain((10, 10), Terrain::Difficult);
        grid.set_terrain((15, 15), Terrain::Hazard);

        let data = grid.to_dict();
        let restored = Grid::from_dict(&data);

        assert_eq!(restored.width, 24);
        assert_eq!(restored.height, 24);
        assert!(!restored.passable((5, 5)));
        assert!(restored.difficult((10, 10)));
        assert!(restored.hazard((15, 15)));
    }

    #[test]
    fn test_segment_cells_straight() {
        let cells = segment_cells((0.5, 0.5), (3.5, 0.5));
        assert_eq!(cells, vec![(0, 0), (1, 0), (2, 0), (3, 0)]);
    }

    #[test]
    fn test_segment_cells_diagonal() {
        let cells = segment_cells((0.5, 0.5), (2.5, 2.5));
        // Diagonal: should step through corners
        assert!(cells.contains(&(0, 0)));
        assert!(cells.contains(&(2, 2)));
    }
}
