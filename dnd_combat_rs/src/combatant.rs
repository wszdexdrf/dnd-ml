//! Combatant: an entity on the grid.
//!
//! State is Markov-sufficient and fully serializable.

use serde::{Deserialize, Serialize};

use crate::compiler::{compile_statblock, CompiledStatblock};
use crate::conditions::ConditionTracker;
use crate::grid::Cell;

const DEFAULT_SPEED: i32 = 30;

pub fn size_footprint(size: &str) -> i32 {
    match size {
        "T" | "S" | "M" => 1,
        "L" => 2,
        "H" => 3,
        "G" => 4,
        _ => 1,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Combatant {
    pub cid: String,
    pub name: String,
    pub faction: String,
    pub max_hp: i32,
    pub ac: i32,
    pub stats: Stats,
    pub speed: i32,
    pub size: String,
    pub cr: f64,
    pub statblock: CompiledStatblock,
    pub saves: Saves,
    pub damage_resist: Vec<String>,
    pub damage_immune: Vec<String>,
    pub damage_vuln: Vec<String>,
    pub condition_immunities: Vec<String>,

    // Mutable combat state
    pub position: Cell,
    pub current_hp: i32,
    pub temp_hp: i32,
    pub reaction_used: bool,
    pub concentrating_on: Option<String>,
    pub legendary_actions_left: i32,
    pub legendary_resist_left: i32,
    pub action_uses: std::collections::HashMap<String, i32>,
    pub recharge_ready: std::collections::HashMap<String, bool>,
    pub condition_tracker: ConditionTracker,

    /// True once this combatant's death has been tallied into a StepInfo's kill
    /// count, so a kill is counted exactly once. Mirrors grid_env's `_counted_dead`.
    #[serde(default)]
    pub counted_dead: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Stats {
    pub str_: i32,
    pub dex: i32,
    pub con: i32,
    pub int: i32,
    pub wis: i32,
    pub cha: i32,
}

impl Stats {
    pub fn get(&self, stat: &str) -> i32 {
        match stat {
            "str" => self.str_,
            "dex" => self.dex,
            "con" => self.con,
            "int" => self.int,
            "wis" => self.wis,
            "cha" => self.cha,
            _ => 10,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Saves {
    #[serde(flatten)]
    pub values: std::collections::HashMap<String, i32>,
}

impl Combatant {
    pub fn new(
        cid: String,
        name: String,
        faction: String,
        max_hp: i32,
        ac: i32,
        stats: Stats,
        speed: i32,
        size: String,
        cr: f64,
        statblock: CompiledStatblock,
    ) -> Self {
        let mut c = Self {
            cid,
            name,
            faction,
            max_hp,
            ac,
            stats,
            speed,
            size,
            cr,
            statblock,
            saves: Saves::default(),
            damage_resist: Vec::new(),
            damage_immune: Vec::new(),
            damage_vuln: Vec::new(),
            condition_immunities: Vec::new(),
            position: (0, 0),
            current_hp: max_hp,
            temp_hp: 0,
            reaction_used: false,
            concentrating_on: None,
            legendary_actions_left: 0,
            legendary_resist_left: 0,
            action_uses: std::collections::HashMap::new(),
            recharge_ready: std::collections::HashMap::new(),
            condition_tracker: ConditionTracker::new(),
            counted_dead: false,
        };
        c.init_resources();
        c
    }

    fn init_resources(&mut self) {
        for action in self.statblock.all_actions() {
            if let Some(max_uses) = action.max_uses {
                self.action_uses
                    .entry(action.name.clone())
                    .or_insert(max_uses);
            }
            if action.recharge_min.is_some() {
                self.recharge_ready
                    .entry(action.name.clone())
                    .or_insert(true);
            }
        }
        if self.legendary_actions_left == 0 {
            self.legendary_actions_left = self.statblock.legendary_action_budget;
        }
        if self.legendary_resist_left == 0 {
            self.legendary_resist_left = self.statblock.legendary_resistances;
        }
    }

    // -- geometry --

    pub fn footprint(&self) -> i32 {
        size_footprint(&self.size)
    }

    pub fn occupied_cells(&self) -> Vec<Cell> {
        self.occupied_cells_at(self.position)
    }

    pub fn occupied_cells_at(&self, anchor: Cell) -> Vec<Cell> {
        let d = self.footprint();
        let mut cells = Vec::with_capacity((d * d) as usize);
        for dx in 0..d {
            for dy in 0..d {
                cells.push((anchor.0 + dx, anchor.1 + dy));
            }
        }
        cells
    }

    // -- stats --

    pub fn modifier(&self, stat: &str) -> i32 {
        // Floor division so odd scores below 10 round toward -inf, matching 5e
        // (and grid_env's `math.floor((stat-10)/2)`). Plain `/` truncates toward
        // zero, giving STR 7 a -1 instead of the correct -2.
        (self.stats.get(stat) - 10).div_euclid(2)
    }

    pub fn save_mod(&self, stat: &str) -> i32 {
        self.saves
            .values
            .get(stat)
            .copied()
            .unwrap_or_else(|| self.modifier(stat))
    }

    pub fn is_alive(&self) -> bool {
        self.current_hp > 0
    }

    // -- damage / healing --

    pub fn damage_multiplier(&self, damage_type: Option<&str>) -> f64 {
        let dt = damage_type.unwrap_or("").to_lowercase();
        if dt.is_empty() {
            return 1.0;
        }
        if self.damage_immune.iter().any(|d| d == &dt) {
            return 0.0;
        }
        let mut mult = 1.0;
        if self.damage_resist.iter().any(|d| d == &dt) {
            mult *= 0.5;
        }
        if self.damage_vuln.iter().any(|d| d == &dt) {
            mult *= 2.0;
        }
        mult
    }

    /// Apply damage after resist/immune/vuln, draining temp HP first.
    /// Returns HP actually lost.
    pub fn apply_damage(&mut self, amount: i32, damage_type: Option<&str>) -> i32 {
        let dealt = (amount as f64 * self.damage_multiplier(damage_type)) as i32;
        if self.temp_hp > 0 {
            let absorbed = dealt.min(self.temp_hp);
            self.temp_hp -= absorbed;
            let remaining = dealt - absorbed;
            self.current_hp = (self.current_hp - remaining).max(0);
        } else {
            self.current_hp = (self.current_hp - dealt).max(0);
        }
        dealt
    }

    // -- conditions --

    pub fn is_immune_to_condition(&self, name: &str) -> bool {
        self.condition_immunities
            .iter()
            .any(|c| c.eq_ignore_ascii_case(name))
    }

    pub fn apply_condition(
        &mut self,
        name: &str,
        source: Option<String>,
        duration: Option<i32>,
    ) -> bool {
        if self.is_immune_to_condition(name) {
            return false;
        }
        self.condition_tracker.add(name, source, duration);
        true
    }

    pub fn has_condition(&self, name: &str) -> bool {
        self.condition_tracker.has(name)
    }

    pub fn effective_speed(&self) -> i32 {
        self.condition_tracker.get_effective_speed(self.speed)
    }

    pub fn can_act(&self) -> bool {
        self.is_alive() && !self.condition_tracker.prevents_actions()
    }

    // -- construction from 5etools JSON --

    pub fn from_monster_json(
        monster_json: &serde_json::Value,
        cid: &str,
        faction: &str,
    ) -> Option<Self> {
        let name = monster_json.get("name")?.as_str()?.to_string();

        let size = monster_json
            .get("size")
            .and_then(|v| {
                if let Some(arr) = v.as_array() {
                    arr.first().and_then(|s| s.as_str()).map(|s| s.to_string())
                } else {
                    v.as_str().map(|s| s.to_string())
                }
            })
            .unwrap_or_else(|| "M".to_string());

        let speed = parse_speed(monster_json);
        let ac = parse_ac(monster_json)?;
        let cr = parse_cr(monster_json);
        let max_hp = monster_json
            .get("hp")
            .and_then(|hp| hp.get("average"))
            .and_then(|v| v.as_i64())
            .unwrap_or(1) as i32;

        let stats = Stats {
            str_: monster_json.get("str").and_then(|v| v.as_i64()).unwrap_or(10) as i32,
            dex: monster_json.get("dex").and_then(|v| v.as_i64()).unwrap_or(10) as i32,
            con: monster_json.get("con").and_then(|v| v.as_i64()).unwrap_or(10) as i32,
            int: monster_json.get("int").and_then(|v| v.as_i64()).unwrap_or(10) as i32,
            wis: monster_json.get("wis").and_then(|v| v.as_i64()).unwrap_or(10) as i32,
            cha: monster_json.get("cha").and_then(|v| v.as_i64()).unwrap_or(10) as i32,
        };

        let saves = parse_saves(monster_json);
        let statblock = compile_statblock(monster_json);

        let mut combatant = Self::new(
            cid.to_string(),
            name,
            faction.to_string(),
            max_hp,
            ac,
            stats,
            speed,
            size,
            cr,
            statblock,
        );
        combatant.saves = saves;
        combatant.damage_resist = extract_damage_types(monster_json.get("resist"));
        combatant.damage_immune = extract_damage_types(monster_json.get("immune"));
        combatant.damage_vuln = extract_damage_types(monster_json.get("vulnerable"));
        combatant.condition_immunities = extract_condition_immunities(monster_json);

        Some(combatant)
    }

    pub fn reset_for_combat(&mut self, position: Cell) {
        self.position = position;
        self.current_hp = self.max_hp;
        self.temp_hp = 0;
        self.reaction_used = false;
        self.concentrating_on = None;
        self.counted_dead = false;
        self.condition_tracker.clear();
        self.action_uses.clear();
        self.recharge_ready.clear();
        self.legendary_actions_left = 0;
        self.legendary_resist_left = 0;
        self.init_resources();
    }
}

// -- Parsing helpers --

fn parse_speed(json: &serde_json::Value) -> i32 {
    let speed_data = match json.get("speed") {
        Some(v) => v,
        None => return DEFAULT_SPEED,
    };

    if let Some(obj) = speed_data.as_object() {
        if let Some(walk) = obj.get("walk") {
            if let Some(n) = walk.as_i64() {
                return n as i32;
            }
            if let Some(inner) = walk.as_object() {
                if let Some(n) = inner.get("number").and_then(|v| v.as_i64()) {
                    return n as i32;
                }
            }
        }
        // Fallback: max of all speed values
        let mut max_speed = DEFAULT_SPEED;
        for val in obj.values() {
            if let Some(n) = val.as_i64() {
                max_speed = max_speed.max(n as i32);
            } else if let Some(inner) = val.as_object() {
                if let Some(n) = inner.get("number").and_then(|v| v.as_i64()) {
                    max_speed = max_speed.max(n as i32);
                }
            }
        }
        max_speed
    } else {
        DEFAULT_SPEED
    }
}

fn parse_ac(json: &serde_json::Value) -> Option<i32> {
    let ac_arr = json.get("ac")?.as_array()?;
    let ac0 = ac_arr.first()?;
    if let Some(n) = ac0.as_i64() {
        Some(n as i32)
    } else if let Some(obj) = ac0.as_object() {
        obj.get("ac").and_then(|v| v.as_i64()).map(|n| n as i32)
    } else {
        None
    }
}

fn parse_cr(json: &serde_json::Value) -> f64 {
    match json.get("cr") {
        Some(v) => {
            if let Some(n) = v.as_f64() {
                n
            } else if let Some(s) = v.as_str() {
                if let Some((num, den)) = s.split_once('/') {
                    num.parse::<f64>().unwrap_or(0.0) / den.parse::<f64>().unwrap_or(1.0)
                } else {
                    s.parse().unwrap_or(0.0)
                }
            } else if let Some(obj) = v.as_object() {
                obj.get("cr")
                    .and_then(|v| v.as_str())
                    .and_then(|s| {
                        if let Some((num, den)) = s.split_once('/') {
                            Some(
                                num.parse::<f64>().unwrap_or(0.0)
                                    / den.parse::<f64>().unwrap_or(1.0),
                            )
                        } else {
                            s.parse().ok()
                        }
                    })
                    .unwrap_or(0.0)
            } else {
                0.0
            }
        }
        None => 0.0,
    }
}

fn parse_saves(json: &serde_json::Value) -> Saves {
    let mut saves = Saves::default();
    if let Some(obj) = json.get("save").and_then(|v| v.as_object()) {
        for (key, val) in obj {
            let stat = key[..3].to_lowercase();
            if let Some(s) = val.as_str() {
                if let Ok(n) = s.trim_start_matches('+').parse::<i32>() {
                    saves.values.insert(stat, n);
                }
            } else if let Some(n) = val.as_i64() {
                saves.values.insert(stat, n as i32);
            }
        }
    }
    saves
}

fn extract_damage_types(value: Option<&serde_json::Value>) -> Vec<String> {
    let mut types = Vec::new();
    fn walk(item: &serde_json::Value, out: &mut Vec<String>) {
        match item {
            serde_json::Value::String(s) => {
                out.push(s.to_lowercase());
            }
            serde_json::Value::Array(arr) => {
                for sub in arr {
                    walk(sub, out);
                }
            }
            serde_json::Value::Object(obj) => {
                for key in &["resist", "immune", "vulnerable"] {
                    if let Some(inner) = obj.get(*key) {
                        walk(inner, out);
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(v) = value {
        walk(v, &mut types);
    }
    types.sort();
    types.dedup();
    types
}

fn extract_condition_immunities(json: &serde_json::Value) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(arr) = json.get("conditionImmune").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(s) = item.as_str() {
                out.push(s.to_lowercase());
            } else if let Some(obj) = item.as_object() {
                if let Some(inner) = obj.get("conditionImmune").and_then(|v| v.as_array()) {
                    for s in inner.iter().filter_map(|v| v.as_str()) {
                        out.push(s.to_lowercase());
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
pub(crate) fn empty_statblock() -> CompiledStatblock {
    CompiledStatblock {
        actions: Vec::new(),
        legendary_actions: Vec::new(),
        multiattack: Vec::new(),
        legendary_action_budget: 0,
        legendary_resistances: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_stat(stat: &str, val: i32) -> Combatant {
        let mut stats = Stats {
            str_: 10,
            dex: 10,
            con: 10,
            int: 10,
            wis: 10,
            cha: 10,
        };
        match stat {
            "str" => stats.str_ = val,
            "dex" => stats.dex = val,
            "con" => stats.con = val,
            "int" => stats.int = val,
            "wis" => stats.wis = val,
            "cha" => stats.cha = val,
            _ => {}
        }
        Combatant::new(
            "a".into(),
            "A".into(),
            "x".into(),
            10,
            12,
            stats,
            30,
            "M".into(),
            1.0,
            empty_statblock(),
        )
    }

    #[test]
    fn modifier_floors_toward_negative_infinity() {
        // 5e: floor((score-10)/2). Plain truncating division gets odd sub-10 wrong.
        assert_eq!(with_stat("str", 7).modifier("str"), -2);
        assert_eq!(with_stat("str", 5).modifier("str"), -3);
        assert_eq!(with_stat("str", 9).modifier("str"), -1);
        assert_eq!(with_stat("str", 8).modifier("str"), -1);
        assert_eq!(with_stat("str", 1).modifier("str"), -5);
        // Non-negative cases unchanged.
        assert_eq!(with_stat("str", 10).modifier("str"), 0);
        assert_eq!(with_stat("str", 13).modifier("str"), 1);
        assert_eq!(with_stat("str", 16).modifier("str"), 3);
        assert_eq!(with_stat("str", 20).modifier("str"), 5);
    }

    #[test]
    fn damage_multiplier_resist_immune_vuln() {
        let mut c = with_stat("str", 10);
        c.damage_resist = vec!["fire".into()];
        c.damage_immune = vec!["poison".into()];
        c.damage_vuln = vec!["cold".into()];
        assert_eq!(c.damage_multiplier(Some("fire")), 0.5);
        assert_eq!(c.damage_multiplier(Some("poison")), 0.0);
        assert_eq!(c.damage_multiplier(Some("cold")), 2.0);
        assert_eq!(c.damage_multiplier(Some("acid")), 1.0);
        assert_eq!(c.damage_multiplier(None), 1.0);
    }
}
