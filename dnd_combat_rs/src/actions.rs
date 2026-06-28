//! Legal intent enumeration.
//!
//! Generates all legal actions for the current decider, including attack intents,
//! area intents, movement intents, and pass. Ported from grid_env/actions.py.

use std::collections::{HashMap, HashSet};

use crate::combatant::Combatant;
use crate::compiler::CompiledAction;
use crate::dice::average_damage;
use crate::grid::{Cell, Cover, Grid, FEET_PER_SQUARE};
use crate::pathfinding::{PathResult, ThreatZone, compute_threat_zone, dijkstra};
use crate::resolver::creature_distance;

/// A discrete turn choice the acting combatant can make.
#[derive(Debug, Clone)]
pub struct Intent {
    pub kind: IntentKind,
    pub label: String,
    pub destination: Option<Cell>,
    pub path: Option<PathResult>,
    pub target_id: Option<String>,
    pub target_ids: Vec<String>,
    pub ally_ids: Vec<String>,
    pub components: Vec<CompiledAction>,
    pub action: Option<CompiledAction>,
    pub is_disengage: bool,
    pub annotation: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntentKind {
    Attack,
    Area,
    Move,
    Pass,
}

impl Intent {
    pub fn pass() -> Self {
        Self {
            kind: IntentKind::Pass,
            label: "Hold position".to_string(),
            destination: None,
            path: None,
            target_id: None,
            target_ids: Vec::new(),
            ally_ids: Vec::new(),
            components: Vec::new(),
            action: None,
            is_disengage: false,
            annotation: "no move, no action".to_string(),
        }
    }

    /// Get CIDs of enemies whose threat zones we traverse (for OA).
    pub fn provokers(&self) -> &[String] {
        self.path
            .as_ref()
            .map(|p| p.provokers.as_slice())
            .unwrap_or(&[])
    }
}

/// Summary of an intent for the UI (without full internal data).
#[derive(Debug, Clone)]
pub struct IntentSummary {
    pub id: usize,
    pub label: String,
    pub annotation: String,
    pub kind: IntentKind,
}

/// Generate all legal intents for the given actor.
pub fn legal_intents(
    combatants: &[Combatant],
    actor_idx: usize,
    grid: &Grid,
    legendary: bool,
) -> Vec<Intent> {
    let actor = &combatants[actor_idx];
    if !actor.is_alive() {
        return Vec::new();
    }
    if !legendary && !actor.can_act() {
        return Vec::new();
    }

    if legendary {
        return legendary_intents(combatants, actor_idx, grid);
    }

    let budget = actor.effective_speed();
    let blocked = blocked_cells(combatants, actor_idx);
    let threat_zones = enemy_threat_zones(combatants, actor_idx);
    let oa_penalty = 20.0; // High penalty to avoid OAs when possible

    let mut grid_clone = grid.copy();
    let reach_map = dijkstra(
        &grid_clone,
        actor.position,
        actor.footprint(),
        budget,
        &blocked,
        &threat_zones,
        oa_penalty,
    );

    // The actor can also act from where it stands
    let mut full_reach = reach_map;
    full_reach.entry(actor.position).or_insert_with(|| PathResult {
        cells: vec![actor.position],
        real_cost: 0,
        provokers: Vec::new(),
    });

    let enemies: Vec<usize> = combatants
        .iter()
        .enumerate()
        .filter(|(idx, c)| *idx != actor_idx && c.is_alive() && c.faction != actor.faction)
        .map(|(idx, _)| idx)
        .collect();

    let mut intents: Vec<Intent> = Vec::new();

    // Attack intents
    let multiattack_options = &actor.statblock.multiattack;
    let weapon_attacks: Vec<&CompiledAction> = actor
        .statblock
        .actions
        .iter()
        .filter(|a| a.is_attack && action_available(actor, a))
        .collect();

    for &enemy_idx in &enemies {
        intents.extend(attack_intents(
            combatants,
            actor_idx,
            enemy_idx,
            &full_reach,
            multiattack_options,
            &weapon_attacks,
            &mut grid_clone,
        ));
    }

    // Area / save actions
    for action in &actor.statblock.actions {
        if !action_available(actor, action) {
            continue;
        }
        if action.is_area() || (action.is_save && action.area_size > 0) {
            intents.extend(area_intents(
                combatants,
                actor_idx,
                action,
                &enemies,
                &full_reach,
                &mut grid_clone,
            ));
        }
    }

    // Movement intents
    intents.extend(movement_intents(
        combatants,
        actor_idx,
        &full_reach,
        &enemies,
        &mut grid_clone,
    ));

    intents
}

/// Check if an action is available for use.
fn action_available(actor: &Combatant, action: &CompiledAction) -> bool {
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

// -- attack bundles --------------------------------------------------------

fn attack_intents(
    combatants: &[Combatant],
    actor_idx: usize,
    enemy_idx: usize,
    reach_map: &HashMap<Cell, PathResult>,
    multiattack_options: &[crate::compiler::MultiattackOption],
    weapon_attacks: &[&CompiledAction],
    grid: &mut Grid,
) -> Vec<Intent> {
    let actor = &combatants[actor_idx];
    let enemy = &combatants[enemy_idx];
    let mut intents: Vec<Intent> = Vec::new();

    if !multiattack_options.is_empty() && !weapon_attacks.is_empty() {
        let multi = multiattack_options.len() > 1;
        let mut ranged_in_routine: HashSet<String> = HashSet::new();

        for option in multiattack_options {
            let comps = resolve_option(&option.actions, weapon_attacks);
            if comps.is_empty() {
                continue;
            }
            if comps.iter().all(|c| c.is_ranged) {
                if ranged_legal(actor, enemy, &comps[0], grid) {
                    let path = reach_map.get(&actor.position).cloned().unwrap_or_else(|| PathResult {
                        cells: vec![actor.position],
                        real_cost: 0,
                        provokers: Vec::new(),
                    });
                    intents.push(make_attack_intent(
                        combatants,
                        actor_idx,
                        enemy_idx,
                        actor.position,
                        &path,
                        &comps,
                        None,
                        &multiattack_label(&comps, multi),
                    ));
                    for c in &comps {
                        ranged_in_routine.insert(c.name.clone());
                    }
                }
                continue;
            }
            if let Some((anchor, path)) = best_melee_anchor(actor, enemy, &comps, reach_map) {
                intents.push(make_attack_intent(
                    combatants,
                    actor_idx,
                    enemy_idx,
                    anchor,
                    &path,
                    &comps,
                    None,
                    &multiattack_label(&comps, multi),
                ));
            }
        }

        // Offer each ranged weapon not already in a routine as a single attack
        for action in weapon_attacks {
            if action.is_ranged
                && !ranged_in_routine.contains(&action.name)
                && ranged_legal(actor, enemy, action, grid)
            {
                let path = reach_map.get(&actor.position).cloned().unwrap_or_else(|| PathResult {
                    cells: vec![actor.position],
                    real_cost: 0,
                    provokers: Vec::new(),
                });
                intents.push(make_attack_intent(
                    combatants,
                    actor_idx,
                    enemy_idx,
                    actor.position,
                    &path,
                    &[(*action).clone()],
                    Some((*action).clone()),
                    &action.name,
                ));
            }
        }
    } else {
        // No multiattack: one bundle per usable weapon
        for action in weapon_attacks {
            if action.is_melee {
                if let Some((anchor, path)) =
                    best_melee_anchor(actor, enemy, &[(*action).clone()], reach_map)
                {
                    intents.push(make_attack_intent(
                        combatants,
                        actor_idx,
                        enemy_idx,
                        anchor,
                        &path,
                        &[(*action).clone()],
                        Some((*action).clone()),
                        &action.name,
                    ));
                }
            } else if action.is_ranged && ranged_legal(actor, enemy, action, grid) {
                let path = reach_map.get(&actor.position).cloned().unwrap_or_else(|| PathResult {
                    cells: vec![actor.position],
                    real_cost: 0,
                    provokers: Vec::new(),
                });
                intents.push(make_attack_intent(
                    combatants,
                    actor_idx,
                    enemy_idx,
                    actor.position,
                    &path,
                    &[(*action).clone()],
                    Some((*action).clone()),
                    &action.name,
                ));
            }
        }
    }

    intents
}

fn resolve_option(
    option_keywords: &[String],
    weapon_attacks: &[&CompiledAction],
) -> Vec<CompiledAction> {
    let mut comps: Vec<CompiledAction> = Vec::new();
    for keyword in option_keywords {
        if keyword == "melee" || keyword == "ranged" {
            let is_melee = keyword == "melee";
            if let Some(rep) = representative_weapon(weapon_attacks, is_melee) {
                comps.push(rep.clone());
            }
            continue;
        }
        if let Some(matched) = weapon_attacks
            .iter()
            .find(|a| a.name.to_lowercase().contains(keyword))
        {
            comps.push((*matched).clone());
        }
    }
    comps
}

fn representative_weapon<'a>(
    weapon_attacks: &[&'a CompiledAction],
    melee: bool,
) -> Option<&'a CompiledAction> {
    weapon_attacks
        .iter()
        .filter(|a| if melee { a.is_melee } else { a.is_ranged })
        .max_by(|a, b| {
            average_damage(a.damage_formula.as_deref())
                .partial_cmp(&average_damage(b.damage_formula.as_deref()))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .copied()
}

fn multiattack_label(comps: &[CompiledAction], multi: bool) -> String {
    if !multi {
        return "Multiattack".to_string();
    }
    let mut names: Vec<&str> = Vec::new();
    for c in comps {
        if !names.contains(&c.name.as_str()) {
            names.push(&c.name);
        }
    }
    format!("Multiattack ({})", names.join("/"))
}

fn best_melee_anchor(
    actor: &Combatant,
    enemy: &Combatant,
    comps: &[CompiledAction],
    reach_map: &HashMap<Cell, PathResult>,
) -> Option<(Cell, PathResult)> {
    let reach = comps.iter().map(|c| c.reach).max().unwrap_or(5);
    let reach_sq = reach / FEET_PER_SQUARE;

    let mut best: Option<(Cell, PathResult)> = None;
    // Prefer fewest OAs, then least movement; anchor coords break ties
    // deterministically (reach_map is a HashMap with randomized order).
    let mut best_key = (i32::MAX, i32::MAX, i32::MAX, i32::MAX);

    for (anchor, path) in reach_map {
        if anchor_in_reach(actor, *anchor, enemy, reach_sq) {
            let key = (path.provokers.len() as i32, path.real_cost, anchor.0, anchor.1);
            if key < best_key {
                best_key = key;
                best = Some((*anchor, path.clone()));
            }
        }
    }
    best
}

fn anchor_in_reach(actor: &Combatant, anchor: Cell, enemy: &Combatant, reach_sq: i32) -> bool {
    let a_cells = actor.occupied_cells_at(anchor);
    let e_cells = enemy.occupied_cells();
    for (ax, ay) in &a_cells {
        for (ex, ey) in &e_cells {
            if (ax - ex).abs().max((ay - ey).abs()) <= reach_sq {
                return true;
            }
        }
    }
    false
}

fn ranged_legal(actor: &Combatant, enemy: &Combatant, action: &CompiledAction, grid: &mut Grid) -> bool {
    let dist = creature_distance(actor, enemy);
    // range_long/range_normal are already in feet, as is creature_distance.
    let max_range = if action.range_long > 0 {
        action.range_long
    } else {
        action.range_normal
    };
    if max_range > 0 && dist > max_range {
        return false;
    }
    let (a_cell, e_cell) = nearest_pair(actor, enemy);
    let cover = grid.cover_between(a_cell, e_cell);
    cover != Cover::Total
}

fn make_attack_intent(
    combatants: &[Combatant],
    actor_idx: usize,
    enemy_idx: usize,
    anchor: Cell,
    path: &PathResult,
    components: &[CompiledAction],
    action: Option<CompiledAction>,
    name: &str,
) -> Intent {
    let actor = &combatants[actor_idx];
    let enemy = &combatants[enemy_idx];
    let mut notes: Vec<String> = Vec::new();
    if path.real_cost > 0 {
        notes.push(format!("move {} ft", path.real_cost));
    }
    if !path.provokers.is_empty() {
        notes.push(format!("provokes {} OA", path.provokers.len()));
    }
    let ends_melee = anchor_in_reach(actor, anchor, enemy, 1);
    notes.push(if ends_melee {
        "ends in melee".to_string()
    } else {
        "at range".to_string()
    });
    let label = format!("{} -> {}", name, enemy.name);

    Intent {
        kind: IntentKind::Attack,
        label,
        destination: Some(anchor),
        path: Some(path.clone()),
        target_id: Some(enemy.cid.clone()),
        target_ids: Vec::new(),
        ally_ids: Vec::new(),
        components: components.to_vec(),
        action,
        is_disengage: false,
        annotation: notes.join("; "),
    }
}

// -- area bundles ----------------------------------------------------------

fn area_intents(
    combatants: &[Combatant],
    actor_idx: usize,
    action: &CompiledAction,
    enemies: &[usize],
    reach_map: &HashMap<Cell, PathResult>,
    grid: &mut Grid,
) -> Vec<Intent> {
    let actor = &combatants[actor_idx];
    let shape = action.area_shape.as_deref().unwrap_or("sphere");

    // Aim points: self for emanation, each enemy position otherwise
    let aims: Vec<Cell> = if shape == "emanation" {
        vec![actor.position]
    } else {
        enemies.iter().map(|&idx| combatants[idx].position).collect()
    };

    // frozenset(hit enemies) -> cheapest (cost, provokers_count, anchor, path, hit_e, hit_a)
    let mut best: HashMap<Vec<String>, (i32, usize, Cell, PathResult, Vec<String>, Vec<String>, String)> =
        HashMap::new();

    for &aim in &aims {
        let aim_name = enemies
            .iter()
            .find(|&&idx| combatants[idx].position == aim)
            .map(|&idx| combatants[idx].name.clone())
            .unwrap_or_default();

        for (anchor, path) in reach_map {
            let (hit_e, hit_a) = area_hits(combatants, actor_idx, action, aim, Some(*anchor), grid);
            if hit_e.is_empty() {
                continue;
            }
            let mut sorted_key = hit_e.clone();
            sorted_key.sort();
            let entry = best.get(&sorted_key);
            let better = match entry {
                None => true,
                Some(existing) => {
                    // cheapest cost, then fewest OAs; anchor coords break ties so
                    // selection is deterministic despite HashMap iteration order.
                    (path.real_cost, path.provokers.len(), anchor.0, anchor.1)
                        < (existing.0, existing.1, existing.2 .0, existing.2 .1)
                }
            };
            if better {
                best.insert(
                    sorted_key,
                    (path.real_cost, path.provokers.len(), *anchor, path.clone(), hit_e, hit_a, aim_name.clone()),
                );
            }
        }
    }

    // Drop dominated options: a hit-set that is a strict subset of another with <= cost
    let all_values: Vec<_> = best.into_iter().collect();
    let mut chosen: Vec<_> = Vec::new();
    for (key, val) in &all_values {
        let key_set: HashSet<&String> = key.iter().collect();
        let dominated = all_values.iter().any(|(other_key, other_val)| {
            if other_key == key {
                return false;
            }
            let other_set: HashSet<&String> = other_key.iter().collect();
            key_set.is_subset(&other_set) && key_set != other_set && other_val.0 <= val.0
        });
        if !dominated {
            chosen.push(val);
        }
    }

    let mut intents: Vec<Intent> = Vec::new();
    for (cost, _prov_count, anchor, path, hit_e, hit_a, aim_name) in chosen {
        let names: Vec<String> = hit_e
            .iter()
            .filter_map(|cid| combatants.iter().find(|c| c.cid == *cid).map(|c| c.name.clone()))
            .collect();
        let mut notes = vec![format!("{} target(s): {}", hit_e.len(), names.join(", "))];
        if *cost > 0 {
            notes.push(format!("move {} ft", cost));
        }
        if !path.provokers.is_empty() {
            notes.push(format!("provokes {} OA", path.provokers.len()));
        }
        if !hit_a.is_empty() {
            notes.push(format!("{} ally hit", hit_a.len()));
        }

        let label = format!(
            "{} ({}ft {}) @ {}",
            action.name,
            action.area_size,
            action.area_shape.as_deref().unwrap_or("sphere"),
            aim_name
        );

        intents.push(Intent {
            kind: IntentKind::Area,
            label,
            destination: Some(*anchor),
            path: Some(path.clone()),
            target_id: None,
            target_ids: hit_e.clone(),
            ally_ids: hit_a.clone(),
            components: Vec::new(),
            action: Some(action.clone()),
            is_disengage: false,
            annotation: notes.join("; "),
        });
    }

    intents
}

fn area_hits(
    combatants: &[Combatant],
    actor_idx: usize,
    action: &CompiledAction,
    aim: Cell,
    origin: Option<Cell>,
    grid: &mut Grid,
) -> (Vec<String>, Vec<String>) {
    let actor = &combatants[actor_idx];
    let size_sq = action.area_size / FEET_PER_SQUARE;
    let shape = action.area_shape.as_deref().unwrap_or("sphere");
    let origin_pos = origin.unwrap_or(actor.position);
    let a_cells = actor.occupied_cells_at(origin_pos);

    let mut enemies: Vec<String> = Vec::new();
    let mut allies: Vec<String> = Vec::new();

    for (idx, c) in combatants.iter().enumerate() {
        if idx == actor_idx || !c.is_alive() {
            continue;
        }

        let caught = match shape {
            "emanation" => {
                // Distance from actor body to target
                let c_cells = c.occupied_cells();
                let near = a_cells
                    .iter()
                    .flat_map(|ac| c_cells.iter().map(move |cc| (ac.0 - cc.0).abs().max((ac.1 - cc.1).abs())))
                    .min()
                    .unwrap_or(i32::MAX);
                near <= size_sq && visible_from_cells(&a_cells, c, grid)
            }
            "sphere" | "radius" | "cylinder" | "cube" => {
                let cell = c.position;
                let center = aim;
                (cell.0 - center.0).abs().max((cell.1 - center.1).abs()) <= size_sq
                    && grid.has_line_of_sight(center, cell)
            }
            "cone" | "line" => {
                // Cone/line from nearest actor cell toward aim
                let apex = a_cells
                    .iter()
                    .min_by_key(|ac| (ac.0 - aim.0).abs().max((ac.1 - aim.1).abs()))
                    .copied()
                    .unwrap_or(origin_pos);
                let cell = c.position;
                let adx = (aim.0 - apex.0) as f64;
                let ady = (aim.1 - apex.1) as f64;
                let cdx = (cell.0 - apex.0) as f64;
                let cdy = (cell.1 - apex.1) as f64;
                let dist = cdx.abs().max(cdy.abs()) as i32;
                if dist > size_sq || dist == 0 {
                    false
                } else if adx == 0.0 && ady == 0.0 {
                    false
                } else {
                    let dot = adx * cdx + ady * cdy;
                    let mag = (adx * adx + ady * ady).sqrt() * (cdx * cdx + cdy * cdy).sqrt();
                    if mag == 0.0 {
                        false
                    } else {
                        let cos = dot / mag;
                        let threshold = if shape == "line" { 0.92 } else { 0.70 };
                        cos >= threshold && grid.has_line_of_sight(apex, cell)
                    }
                }
            }
            _ => false,
        };

        if caught {
            if c.faction != actor.faction {
                enemies.push(c.cid.clone());
            } else {
                allies.push(c.cid.clone());
            }
        }
    }

    (enemies, allies)
}

fn visible_from_cells(a_cells: &[Cell], target: &Combatant, grid: &mut Grid) -> bool {
    let t_cells = target.occupied_cells();
    for ac in a_cells {
        for tc in &t_cells {
            if grid.has_line_of_sight(*ac, *tc) {
                return true;
            }
        }
    }
    false
}

// -- pure movement intents -------------------------------------------------

fn movement_intents(
    combatants: &[Combatant],
    actor_idx: usize,
    reach_map: &HashMap<Cell, PathResult>,
    enemies: &[usize],
    _grid: &mut Grid,
) -> Vec<Intent> {
    let actor = &combatants[actor_idx];
    let mut intents: Vec<Intent> = vec![Intent {
        kind: IntentKind::Pass,
        label: "Hold position".to_string(),
        destination: Some(actor.position),
        path: reach_map.get(&actor.position).cloned(),
        target_id: None,
        target_ids: Vec::new(),
        ally_ids: Vec::new(),
        components: Vec::new(),
        action: None,
        is_disengage: false,
        annotation: "no move, no action".to_string(),
    }];

    if actor.effective_speed() <= 0 {
        return intents;
    }

    if enemies.is_empty() {
        // No enemies to approach/retreat from, but still allow repositioning
        // by adding any reachable cell as a generic move option.
        for (dest, path) in reach_map {
            if *dest == actor.position || path.real_cost == 0 {
                continue;
            }
            intents.push(Intent {
                kind: IntentKind::Move,
                label: "Reposition".to_string(),
                destination: Some(*dest),
                path: Some(path.clone()),
                target_id: None,
                target_ids: Vec::new(),
                ally_ids: Vec::new(),
                components: Vec::new(),
                action: None,
                is_disengage: false,
                annotation: format!("move {} ft", path.real_cost),
            });
            break; // one representative move is enough
        }
        return intents;
    }

    let nearest_enemy_idx = *enemies
        .iter()
        .min_by_key(|&&idx| creature_distance(actor, &combatants[idx]))
        .unwrap();

    // Approach: for each enemy, the reachable cell closest to it
    let mut seen_dest: HashSet<Cell> = HashSet::new();
    seen_dest.insert(actor.position);

    let mut sorted_enemies: Vec<usize> = enemies.to_vec();
    sorted_enemies.sort_by_key(|&idx| creature_distance(actor, &combatants[idx]));

    for &enemy_idx in &sorted_enemies {
        let enemy = &combatants[enemy_idx];
        if let Some((dest, path)) = reach_map
            .iter()
            .min_by_key(|(anchor, _)| (anchor_distance(actor, **anchor, enemy), anchor.0, anchor.1))
        {
            if seen_dest.contains(dest) {
                continue;
            }
            if anchor_distance(actor, *dest, enemy) >= anchor_distance(actor, actor.position, enemy) {
                continue;
            }
            seen_dest.insert(*dest);
            intents.push(Intent {
                kind: IntentKind::Move,
                label: format!("Approach {}", enemy.name),
                destination: Some(*dest),
                path: Some(path.clone()),
                target_id: None,
                target_ids: Vec::new(),
                ally_ids: Vec::new(),
                components: Vec::new(),
                action: None,
                is_disengage: false,
                annotation: format!("move {} ft toward {}", path.real_cost, enemy.name),
            });
        }
    }

    // Retreat: maximize distance from nearest enemy
    let nearest = &combatants[nearest_enemy_idx];
    if let Some((dest, path)) = reach_map
        .iter()
        .max_by_key(|(anchor, _)| (anchor_distance(actor, **anchor, nearest), anchor.0, anchor.1))
    {
        if *dest != actor.position {
            let mut ann = format!("move {} ft away", path.real_cost);
            if !path.provokers.is_empty() {
                ann.push_str(&format!("; provokes {} OA", path.provokers.len()));
            }
            intents.push(Intent {
                kind: IntentKind::Move,
                label: format!("Retreat from {}", nearest.name),
                destination: Some(*dest),
                path: Some(path.clone()),
                target_id: None,
                target_ids: Vec::new(),
                ally_ids: Vec::new(),
                components: Vec::new(),
                action: None,
                is_disengage: false,
                annotation: ann.clone(),
            });

            // Disengage variant if there are OA provokers
            if !path.provokers.is_empty() {
                intents.push(Intent {
                    kind: IntentKind::Move,
                    label: format!("Disengage + retreat from {}", nearest.name),
                    destination: Some(*dest),
                    path: Some(path.clone()),
                    target_id: None,
                    target_ids: Vec::new(),
                    ally_ids: Vec::new(),
                    components: Vec::new(),
                    action: None,
                    is_disengage: true,
                    annotation: format!("move {} ft away, no OA (Disengage)", path.real_cost),
                });
            }
        }
    }

    // Take cover: find reachable cell with best cover from each enemy
    let mut seen_cover_dest: HashSet<Cell> = HashSet::new();
    for &enemy_idx in enemies {
        let enemy = &combatants[enemy_idx];
        if let Some((dest, path, cover)) =
            best_cover_cell(actor, reach_map, enemy, _grid)
        {
            if dest == actor.position || seen_cover_dest.contains(&dest) {
                continue;
            }
            seen_cover_dest.insert(dest);
            let cover_name = match cover {
                Cover::Half => "half",
                Cover::ThreeQuarters => "3/4",
                _ => "cover",
            };
            intents.push(Intent {
                kind: IntentKind::Move,
                label: format!("Take cover from {}", enemy.name),
                destination: Some(dest),
                path: Some(path),
                target_id: None,
                target_ids: Vec::new(),
                ally_ids: Vec::new(),
                components: Vec::new(),
                action: None,
                is_disengage: false,
                annotation: format!("move to {} cover", cover_name),
            });
        }
    }

    intents
}

fn anchor_distance(actor: &Combatant, anchor: Cell, enemy: &Combatant) -> i32 {
    let a_cells = actor.occupied_cells_at(anchor);
    let e_cells = enemy.occupied_cells();
    let mut best = i32::MAX;
    for (ax, ay) in &a_cells {
        for (ex, ey) in &e_cells {
            let d = (ax - ex).abs().max((ay - ey).abs());
            if d < best {
                best = d;
            }
        }
    }
    best
}

fn best_cover_cell(
    _actor: &Combatant,
    reach_map: &HashMap<Cell, PathResult>,
    enemy: &Combatant,
    grid: &mut Grid,
) -> Option<(Cell, PathResult, Cover)> {
    if reach_map.is_empty() {
        return None;
    }

    let mut best: Option<(Cell, PathResult, Cover)> = None;
    let mut best_val = 0i32;

    for (anchor, path) in reach_map {
        let cover = grid.cover_between(*anchor, enemy.position);
        if cover == Cover::Total {
            continue; // Don't hide behind total cover
        }
        let val = cover.ac_bonus();
        if val <= 0 {
            continue;
        }
        // Highest cover; smaller anchor wins ties for deterministic selection.
        let better = match &best {
            None => true,
            Some((ba, _, _)) => val > best_val || (val == best_val && (anchor.0, anchor.1) < (ba.0, ba.1)),
        };
        if better {
            best_val = val;
            best = Some((*anchor, path.clone(), cover));
        }
    }

    best
}

// -- legendary actions -----------------------------------------------------

fn legendary_intents(
    combatants: &[Combatant],
    actor_idx: usize,
    grid: &Grid,
) -> Vec<Intent> {
    let actor = &combatants[actor_idx];
    let enemies: Vec<usize> = combatants
        .iter()
        .enumerate()
        .filter(|(idx, c)| *idx != actor_idx && c.is_alive() && c.faction != actor.faction)
        .map(|(idx, _)| idx)
        .collect();

    // Always offer a "pass" — the creature may choose not to spend a legendary action.
    let mut intents: Vec<Intent> = vec![Intent {
        kind: IntentKind::Pass,
        label: "Pass legendary action".to_string(),
        destination: Some(actor.position),
        path: None,
        target_id: None,
        target_ids: Vec::new(),
        ally_ids: Vec::new(),
        components: Vec::new(),
        action: None,
        is_disengage: false,
        annotation: "spend no legendary actions".to_string(),
    }];
    let mut grid_clone = grid.copy();

    for action in &actor.statblock.legendary_actions {
        if actor.legendary_actions_left < action.legendary_cost {
            continue;
        }
        if !action_available(actor, action) {
            continue;
        }
        if action.is_attack {
            for &enemy_idx in &enemies {
                let enemy = &combatants[enemy_idx];
                let in_range = if action.is_melee {
                    // reach and creature_distance are both in feet.
                    creature_distance(actor, enemy) <= action.reach
                } else {
                    ranged_legal(actor, enemy, action, &mut grid_clone)
                };
                if in_range {
                    intents.push(Intent {
                        kind: IntentKind::Attack,
                        label: format!("[Legendary] {} -> {}", action.name, enemy.name),
                        destination: Some(actor.position),
                        path: None,
                        target_id: Some(enemy.cid.clone()),
                        target_ids: Vec::new(),
                        ally_ids: Vec::new(),
                        components: vec![action.clone()],
                        action: Some(action.clone()),
                        is_disengage: false,
                        annotation: format!("costs {} legendary action(s)", action.legendary_cost),
                    });
                }
            }
        } else if action.is_area() || action.is_save {
            for &enemy_idx in &enemies {
                let enemy = &combatants[enemy_idx];
                let (hit_e, hit_a) =
                    area_hits(combatants, actor_idx, action, enemy.position, None, &mut grid_clone);
                if !hit_e.is_empty() {
                    intents.push(Intent {
                        kind: IntentKind::Area,
                        label: format!("[Legendary] {}", action.name),
                        destination: Some(actor.position),
                        path: None,
                        target_id: None,
                        target_ids: hit_e,
                        ally_ids: hit_a,
                        components: Vec::new(),
                        action: Some(action.clone()),
                        is_disengage: false,
                        annotation: format!("costs {} LA", action.legendary_cost),
                    });
                    break; // Only one area option per legendary action
                }
            }
        }
    }

    intents
}

// -- shared helpers --------------------------------------------------------

/// Compute enemy threat zones for OA-aware pathfinding.
pub fn enemy_threat_zones(combatants: &[Combatant], actor_idx: usize) -> Vec<ThreatZone> {
    let actor = &combatants[actor_idx];
    let mut zones: Vec<ThreatZone> = Vec::new();
    for (idx, enemy) in combatants.iter().enumerate() {
        if idx == actor_idx || !enemy.is_alive() || enemy.faction == actor.faction {
            continue;
        }
        if !enemy.can_act() || enemy.reaction_used {
            continue;
        }
        let reach = max_melee_reach(enemy);
        if reach <= 0 {
            continue;
        }
        let cells = compute_threat_zone(enemy.position, enemy.footprint(), reach);
        zones.push(ThreatZone {
            cid: enemy.cid.clone(),
            cells,
        });
    }
    zones
}

fn max_melee_reach(c: &Combatant) -> i32 {
    c.statblock
        .actions
        .iter()
        .filter(|a| a.is_attack && a.is_melee)
        .map(|a| a.reach)
        .max()
        .unwrap_or(5)
}

fn blocked_cells(combatants: &[Combatant], actor_idx: usize) -> HashSet<Cell> {
    let mut blocked = HashSet::new();
    for (idx, c) in combatants.iter().enumerate() {
        if idx == actor_idx || !c.is_alive() {
            continue;
        }
        for cell in c.occupied_cells() {
            blocked.insert(cell);
        }
    }
    blocked
}

fn nearest_pair(a: &Combatant, b: &Combatant) -> (Cell, Cell) {
    let mut best = i32::MAX;
    let mut pair = (a.position, b.position);
    for ca in a.occupied_cells() {
        for cb in b.occupied_cells() {
            let d = (ca.0 - cb.0).abs().max((ca.1 - cb.1).abs());
            if d < best {
                best = d;
                pair = (ca, cb);
            }
        }
    }
    pair
}
