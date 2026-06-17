//! Scenario generation and serialization.
//!
//! A Scenario is a serialized state template for reproducible episodes.

use rand::Rng;
use rand::rngs::SmallRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

use crate::combatant::Combatant;
use crate::game::MarkovGame;
use crate::grid::{Cell, Grid, GridData, Terrain};

const MIN_GRID: i32 = 20;

/// A serializable combat scenario.
#[derive(Debug, Clone)]
pub struct Scenario {
    pub grid: Grid,
    pub combatants: Vec<Combatant>,
    pub flanking_enabled: bool,
    pub seed: Option<u64>,
    pub meta: ScenarioMeta,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScenarioMeta {
    pub boss: Option<String>,
    pub party_size: Option<usize>,
}

impl Scenario {
    pub fn make_game(&self, seed: u64) -> MarkovGame {
        // Clone combatants via serialization for isolation
        let clones: Vec<Combatant> = self
            .combatants
            .iter()
            .map(|c| {
                let json = serde_json::to_value(c).unwrap();
                serde_json::from_value(json).unwrap()
            })
            .collect();
        MarkovGame::new(self.grid.copy(), clones, seed, self.flanking_enabled)
    }

    pub fn to_dict(&self) -> ScenarioData {
        ScenarioData {
            grid: self.grid.to_dict(),
            combatants: self
                .combatants
                .iter()
                .map(|c| serde_json::to_value(c).unwrap())
                .collect(),
            flanking_enabled: self.flanking_enabled,
            seed: self.seed,
            meta: self.meta.clone(),
        }
    }

    pub fn from_dict(data: &ScenarioData) -> Self {
        Self {
            grid: Grid::from_dict(&data.grid),
            combatants: data
                .combatants
                .iter()
                .map(|v| serde_json::from_value(v.clone()).unwrap())
                .collect(),
            flanking_enabled: data.flanking_enabled,
            seed: data.seed,
            meta: data.meta.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioData {
    pub grid: GridData,
    pub combatants: Vec<serde_json::Value>,
    pub flanking_enabled: bool,
    pub seed: Option<u64>,
    pub meta: ScenarioMeta,
}

/// Scatter terrain features onto the grid.
pub fn scatter_terrain(grid: &mut Grid, rng: &mut impl Rng, n_features: i32) {
    let choices = [Terrain::Wall, Terrain::Obstacle, Terrain::Difficult, Terrain::Hazard];
    let weights = [25u32, 30, 35, 10];
    let total_weight: u32 = weights.iter().sum();

    for _ in 0..n_features {
        let x = rng.gen_range(2..grid.width - 2);
        let y = rng.gen_range(2..grid.height - 2);

        // Weighted random choice
        let mut r = rng.gen_range(0..total_weight);
        let mut terrain = Terrain::Difficult;
        for (i, &w) in weights.iter().enumerate() {
            if r < w {
                terrain = choices[i];
                break;
            }
            r -= w;
        }

        grid.set_terrain((x, y), terrain);
        if matches!(terrain, Terrain::Difficult | Terrain::Hazard) && rng.gen_bool(0.5) {
            grid.set_terrain((x + 1, y), terrain);
        }
    }
}

/// Randomize starting resources for a combatant.
pub fn randomize_resources(c: &mut Combatant, rng: &mut impl Rng) {
    if rng.gen_bool(0.5) {
        c.current_hp = (c.max_hp as f64 * rng.gen_range(0.4..1.0)) as i32;
        c.current_hp = c.current_hp.max(1);
    }
    let action_names: Vec<String> = c.action_uses.keys().cloned().collect();
    for name in &action_names {
        if let Some(uses) = c.action_uses.get(name).copied() {
            if uses > 0 && rng.gen_bool(0.4) {
                c.action_uses.insert(name.clone(), rng.gen_range(0..=uses));
            }
        }
    }
    if c.legendary_resist_left > 0 && rng.gen_bool(0.4) {
        c.legendary_resist_left = rng.gen_range(0..=c.legendary_resist_left);
    }
}

/// Generate a boss-vs-party scenario.
pub fn generate_scenario(
    boss_json: &serde_json::Value,
    party_jsons: &[serde_json::Value],
    seed: u64,
    width: i32,
    height: i32,
    do_randomize_resources: bool,
    n_terrain: i32,
) -> Option<Scenario> {
    let width = width.max(MIN_GRID);
    let height = height.max(MIN_GRID);
    let mut rng = SmallRng::seed_from_u64(seed);

    let mut grid = Grid::new(width, height);
    scatter_terrain(&mut grid, &mut rng, n_terrain);

    let mut combatants: Vec<Combatant> = Vec::new();
    let mut occupied: HashSet<Cell> = HashSet::new();

    // Place boss (center-top region)
    let boss = Combatant::from_monster_json(boss_json, "boss", "monster")?;
    let boss_region = (width / 2 - 2, 2, width / 2 + 2, 6);
    let boss_pos = free_cell(&grid, &occupied, &mut rng, boss_region, boss.footprint())?;
    let mut boss = boss;
    boss.position = boss_pos;
    for cell in boss.occupied_cells() {
        occupied.insert(cell);
    }
    combatants.push(boss);

    // Place party (bottom region)
    for (i, pj) in party_jsons.iter().enumerate() {
        let cid = format!("pc{i}");
        let mut pc = Combatant::from_monster_json(pj, &cid, "party")?;
        let region = (2, height - 7, width - 3, height - 3);
        let pos = free_cell(&grid, &occupied, &mut rng, region, pc.footprint())?;
        pc.position = pos;
        for cell in pc.occupied_cells() {
            occupied.insert(cell);
        }
        combatants.push(pc);
    }

    if do_randomize_resources {
        for c in &mut combatants {
            randomize_resources(c, &mut rng);
        }
    }

    let boss_name = combatants[0].name.clone();
    Some(Scenario {
        grid,
        combatants,
        flanking_enabled: true,
        seed: Some(seed),
        meta: ScenarioMeta {
            boss: Some(boss_name),
            party_size: Some(party_jsons.len()),
        },
    })
}

fn free_cell(
    grid: &Grid,
    occupied: &HashSet<Cell>,
    rng: &mut impl Rng,
    region: (i32, i32, i32, i32),
    footprint: i32,
) -> Option<Cell> {
    let (x0, y0, x1, y1) = region;
    for _ in 0..500 {
        let x = rng.gen_range(x0.max(0)..=(x1.min(grid.width - footprint)));
        let y = rng.gen_range(y0.max(0)..=(y1.min(grid.height - footprint)));
        let cells: Vec<Cell> = (0..footprint)
            .flat_map(|dx| (0..footprint).map(move |dy| (x + dx, y + dy)))
            .collect();
        if cells.iter().all(|c| grid.passable(*c) && !occupied.contains(c)) {
            return Some((x, y));
        }
    }
    // Fallback: scan the whole grid
    for x in 0..=(grid.width - footprint) {
        for y in 0..=(grid.height - footprint) {
            let cells: Vec<Cell> = (0..footprint)
                .flat_map(|dx| (0..footprint).map(move |dy| (x + dx, y + dy)))
                .collect();
            if cells.iter().all(|c| grid.passable(*c) && !occupied.contains(c)) {
                return Some((x, y));
            }
        }
    }
    None
}
