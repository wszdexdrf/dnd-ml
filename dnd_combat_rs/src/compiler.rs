//! Statblock compilation from 5etools JSON.
//!
//! Parses monster actions, multiattack, and special abilities into a structured
//! format the game engine can resolve.

use serde::{Deserialize, Serialize};

/// A single compiled action (attack or save-based effect).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledAction {
    pub name: String,
    pub is_attack: bool,
    pub is_melee: bool,
    pub is_ranged: bool,
    pub is_save: bool,
    pub to_hit: i32,
    pub reach: i32,
    pub range_normal: i32,
    pub range_long: i32,
    pub damage_formula: Option<String>,
    pub damage_type: Option<String>,
    pub save_dc: i32,
    pub save_ability: Option<String>,
    pub condition: Option<String>,
    pub condition_duration: Option<i32>,
    pub condition_save_ends: bool,
    /// Area targeting
    pub area_shape: Option<String>,
    pub area_size: i32,
    /// Half damage on successful save
    pub half_on_save: bool,
    /// Resource management
    pub max_uses: Option<i32>,
    pub recharge_min: Option<i32>,
    pub legendary_cost: i32,
    /// Whether this action parsed successfully
    pub parse_ok: bool,
}

impl CompiledAction {
    pub fn is_area(&self) -> bool {
        self.area_shape.is_some()
    }
}

/// A compiled multiattack option (e.g., "two claw attacks and one bite").
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiattackOption {
    /// Action names in this combo (with repetitions).
    pub actions: Vec<String>,
}

/// A complete compiled statblock for one creature.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledStatblock {
    pub actions: Vec<CompiledAction>,
    pub legendary_actions: Vec<CompiledAction>,
    pub multiattack: Vec<MultiattackOption>,
    pub legendary_action_budget: i32,
    pub legendary_resistances: i32,
}

impl CompiledStatblock {
    pub fn all_actions(&self) -> impl Iterator<Item = &CompiledAction> {
        self.actions.iter().chain(self.legendary_actions.iter())
    }

    pub fn to_dict(&self) -> serde_json::Value {
        serde_json::to_value(self).unwrap_or_default()
    }

    pub fn from_dict(data: &serde_json::Value) -> Self {
        serde_json::from_value(data.clone()).unwrap_or_else(|_| Self {
            actions: Vec::new(),
            legendary_actions: Vec::new(),
            multiattack: Vec::new(),
            legendary_action_budget: 0,
            legendary_resistances: 0,
        })
    }
}

/// Compile a 5etools monster JSON into a structured statblock.
pub fn compile_statblock(monster_json: &serde_json::Value) -> CompiledStatblock {
    let mut actions = Vec::new();
    let mut legendary_actions = Vec::new();
    let mut multiattack = Vec::new();
    let mut legendary_action_budget = 0;
    let mut legendary_resistances = 0;

    // Parse regular actions
    if let Some(action_arr) = monster_json.get("action").and_then(|v| v.as_array()) {
        for action_json in action_arr {
            if let Some(name) = action_json.get("name").and_then(|v| v.as_str()) {
                if name.to_lowercase() == "multiattack" {
                    // Parse multiattack text into options
                    if let Some(entries) = action_json.get("entries").and_then(|v| v.as_array()) {
                        multiattack = parse_multiattack(entries);
                    }
                } else {
                    if let Some(compiled) = compile_action(action_json, false) {
                        actions.push(compiled);
                    }
                }
            }
        }
    }

    // Parse legendary actions
    if let Some(la_arr) = monster_json
        .get("legendaryActions")
        .or_else(|| monster_json.get("legendary"))
        .and_then(|v| v.as_array())
    {
        for la_json in la_arr {
            if let Some(compiled) = compile_action(la_json, true) {
                legendary_actions.push(compiled);
            }
        }
    }

    // Legendary action budget
    if let Some(lg) = monster_json.get("legendaryActions") {
        if lg.is_array() && !lg.as_array().unwrap().is_empty() {
            legendary_action_budget = 3; // default 5e budget
        }
    }
    if let Some(lg) = monster_json.get("legendary") {
        if lg.is_array() && !lg.as_array().unwrap().is_empty() {
            legendary_action_budget = 3;
        }
    }
    if let Some(lg_group) = monster_json.get("legendaryGroup") {
        if lg_group.is_object() {
            legendary_action_budget = 3;
        }
    }

    // Legendary resistances
    if let Some(trait_arr) = monster_json.get("trait").and_then(|v| v.as_array()) {
        for t in trait_arr {
            if let Some(name) = t.get("name").and_then(|v| v.as_str()) {
                let lower = name.to_lowercase();
                if lower.contains("legendary resistance") {
                    // Parse "Legendary Resistance (3/Day)"
                    legendary_resistances = parse_legendary_resistance_count(name);
                }
            }
        }
    }

    CompiledStatblock {
        actions,
        legendary_actions,
        multiattack,
        legendary_action_budget,
        legendary_resistances,
    }
}

fn compile_action(action_json: &serde_json::Value, is_legendary: bool) -> Option<CompiledAction> {
    let name = action_json.get("name")?.as_str()?.to_string();
    let entries = action_json
        .get("entries")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|e| e.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .unwrap_or_default();

    let mut action = CompiledAction {
        name,
        is_attack: false,
        is_melee: false,
        is_ranged: false,
        is_save: false,
        to_hit: 0,
        reach: 5,
        range_normal: 0,
        range_long: 0,
        damage_formula: None,
        damage_type: None,
        save_dc: 0,
        save_ability: None,
        condition: None,
        condition_duration: None,
        condition_save_ends: false,
        area_shape: None,
        area_size: 0,
        half_on_save: false,
        max_uses: None,
        recharge_min: None,
        legendary_cost: if is_legendary { 1 } else { 0 },
        parse_ok: false,
    };

    // Detect attack type from tags
    let lower = entries.to_lowercase();
    if lower.contains("{@atk mw}") || lower.contains("melee weapon attack") {
        action.is_attack = true;
        action.is_melee = true;
    } else if lower.contains("{@atk rw}") || lower.contains("ranged weapon attack") {
        action.is_attack = true;
        action.is_ranged = true;
    } else if lower.contains("{@atk ms}") || lower.contains("melee spell attack") {
        action.is_attack = true;
        action.is_melee = true;
    } else if lower.contains("{@atk rs}") || lower.contains("ranged spell attack") {
        action.is_attack = true;
        action.is_ranged = true;
    }

    // Parse to_hit: {@hit N}
    if let Some(hit_val) = parse_tag_int(&entries, "{@hit ") {
        action.to_hit = hit_val;
    }

    // Parse reach
    if let Some(reach) = parse_reach(&lower) {
        action.reach = reach;
    }

    // Parse range
    if let Some((normal, long)) = parse_range(&lower) {
        action.range_normal = normal;
        action.range_long = long;
    }

    // Parse damage: {@damage XdY+Z}
    if let Some(dmg) = parse_tag_str(&entries, "{@damage ") {
        action.damage_formula = Some(dmg);
    }
    // Also try {@h } for average + formula
    if action.damage_formula.is_none() {
        if let Some(dmg) = parse_tag_str(&entries, "{@h ") {
            // Sometimes {@h 10} ({@damage 3d6}) format
            if dmg.contains('d') {
                action.damage_formula = Some(dmg);
            }
        }
    }

    // Parse damage type
    if let Some(dtype) = parse_tag_str(&entries, "{@type ") {
        action.damage_type = Some(dtype.to_lowercase());
    } else {
        // Try to find damage type from common patterns
        action.damage_type = extract_damage_type(&lower);
    }

    // Parse save DC: {@dc N}
    if let Some(dc) = parse_tag_int(&entries, "{@dc ") {
        action.save_dc = dc;
        // A roll that is *also* an attack (a rider save on a hit) is not a
        // standalone save action — matches grid_env's `is_save` property.
        action.is_save = !action.is_attack;
        action.save_ability = extract_save_ability(&lower);
    }

    // Parse conditions: {@condition name}
    if let Some(cond) = parse_tag_str(&entries, "{@condition ") {
        action.condition = Some(cond.to_lowercase());
        action.condition_save_ends = lower.contains("save ends") || lower.contains("end of its next turn");
        // Try to parse duration
        action.condition_duration = extract_duration(&lower);
    }

    // Parse area effects
    if let Some((shape, size)) = extract_area(&lower) {
        action.area_shape = Some(shape);
        action.area_size = size;
    }

    // Half damage on save
    action.half_on_save = lower.contains("half as much") || lower.contains("half damage");

    // Recharge
    if let Some(recharge) = parse_tag_int(&entries, "{@recharge ") {
        action.recharge_min = Some(recharge);
    } else if lower.contains("recharge 5") || lower.contains("recharge 5-6") {
        action.recharge_min = Some(5);
    } else if lower.contains("recharge 6") {
        action.recharge_min = Some(6);
    }

    // Legendary cost (from text like "Costs 2 Actions")
    if is_legendary {
        if lower.contains("costs 2") {
            action.legendary_cost = 2;
        } else if lower.contains("costs 3") {
            action.legendary_cost = 3;
        }
    }

    // Mark as successfully parsed if we have enough info
    action.parse_ok = (action.is_attack && action.damage_formula.is_some())
        || (action.is_save && (action.damage_formula.is_some() || action.condition.is_some()))
        || (action.is_attack && action.to_hit != 0);

    Some(action)
}

fn parse_multiattack(entries: &[serde_json::Value]) -> Vec<MultiattackOption> {
    let text = entries
        .iter()
        .filter_map(|e| e.as_str())
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();

    // Strip 5etools tags like {@atk mw}, {@hit 13}, {@damage 2d6+7}, etc.
    let clean = strip_tags(&text);

    let mut options = Vec::new();

    // Split alternatives on " or " — each alternative is one MultiattackOption.
    let parts: Vec<&str> = clean.split(" or ").collect();
    for part in &parts {
        let actions = parse_multiattack_option(part);
        if !actions.is_empty() {
            options.push(MultiattackOption { actions });
        }
    }

    options
}

/// Parse one alternative of a multiattack description into a list of action name tokens.
/// Handles patterns like:
///   "two claw attacks and one bite attack"
///   "one with its bite and two with its claws"
///   "three attacks: one with its bite, one with its claws, and one with its tail"
fn parse_multiattack_option(text: &str) -> Vec<String> {
    // SKIP_WORDS are noise words between the count word and the action name.
    const SKIP_WORDS: &[&str] = &["with", "its", "the", "a", "an", "attack", "attacks", "weapon", "different"];
    const COUNT_WORDS: &[(&str, usize)] = &[
        ("one", 1), ("a", 1), ("an", 1),
        ("two", 2), ("three", 3), ("four", 4), ("five", 5),
    ];

    let mut result = Vec::new();
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut i = 0;

    while i < words.len() {
        let word = words[i].trim_matches(|c: char| !c.is_alphanumeric());

        // Try to match a count word.
        let count_match = COUNT_WORDS.iter().find(|(w, _)| *w == word);
        if let Some(&(_, count)) = count_match {
            // Scan ahead past skip-words to find the action name.
            let mut j = i + 1;
            while j < words.len() {
                let next = words[j].trim_matches(|c: char| !c.is_alphanumeric());
                if SKIP_WORDS.contains(&next) {
                    j += 1;
                    continue;
                }
                // This word is the action name — skip generic filler.
                if !next.is_empty() && next != "and" && next != "or" {
                    for _ in 0..count {
                        result.push(next.to_string());
                    }
                }
                i = j + 1;
                break;
            }
            if j >= words.len() {
                i += 1;
            }
        } else {
            i += 1;
        }
    }

    result
}

/// Remove 5etools inline tags ({@tag content}) from text, keeping only the content.
fn strip_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '{' && chars.peek() == Some(&'@') {
            // Skip past the tag name to the first space or closing brace.
            while let Some(c2) = chars.next() {
                if c2 == ' ' || c2 == '}' {
                    if c2 == '}' { break; }
                    // Now collect the content until '}'.
                    let mut depth = 1usize;
                    for c3 in chars.by_ref() {
                        if c3 == '{' { depth += 1; }
                        else if c3 == '}' {
                            depth -= 1;
                            if depth == 0 { break; }
                        } else {
                            out.push(c3);
                        }
                    }
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn parse_legendary_resistance_count(name: &str) -> i32 {
    // "Legendary Resistance (3/Day)" → 3
    if let Some(start) = name.find('(') {
        if let Some(end) = name.find('/') {
            if end > start {
                return name[start + 1..end].trim().parse().unwrap_or(3);
            }
        }
    }
    3
}

// -- Tag parsing helpers --

fn parse_tag_int(text: &str, prefix: &str) -> Option<i32> {
    let start = text.find(prefix)? + prefix.len();
    let rest = &text[start..];
    let end = rest.find('}')?;
    let val_str = rest[..end].trim().trim_start_matches('+');
    val_str.parse().ok()
}

fn parse_tag_str<'a>(text: &'a str, prefix: &str) -> Option<String> {
    let start = text.find(prefix)? + prefix.len();
    let rest = &text[start..];
    let end = rest.find('}')?;
    Some(rest[..end].trim().to_string())
}

fn parse_reach(text: &str) -> Option<i32> {
    // "reach 10 ft"
    let idx = text.find("reach ")?;
    let rest = &text[idx + 6..];
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn parse_range(text: &str) -> Option<(i32, i32)> {
    // "range 150/600 ft" or "range 80 ft"
    let idx = text.find("range ")?;
    let rest = &text[idx + 6..];
    if let Some(slash) = rest.find('/') {
        let normal: i32 = rest[..slash].trim().parse().ok()?;
        let after_slash = &rest[slash + 1..];
        let end = after_slash
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(after_slash.len());
        let long: i32 = after_slash[..end].parse().ok()?;
        Some((normal, long))
    } else {
        let end = rest
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(rest.len());
        let normal: i32 = rest[..end].parse().ok()?;
        Some((normal, normal))
    }
}

fn extract_damage_type(text: &str) -> Option<String> {
    let types = [
        "fire", "cold", "lightning", "thunder", "acid", "poison", "necrotic", "radiant", "force",
        "psychic", "bludgeoning", "piercing", "slashing",
    ];
    // Find the damage type that appears closest after "damage"
    if let Some(dmg_idx) = text.find("damage") {
        let after = &text[..dmg_idx];
        for t in &types {
            if after.contains(t) {
                return Some(t.to_string());
            }
        }
    }
    // Fallback: find any damage type
    for t in &types {
        if text.contains(t) {
            return Some(t.to_string());
        }
    }
    None
}

fn extract_save_ability(text: &str) -> Option<String> {
    let abilities = [
        ("strength", "str"),
        ("dexterity", "dex"),
        ("constitution", "con"),
        ("intelligence", "int"),
        ("wisdom", "wis"),
        ("charisma", "cha"),
    ];
    for (long, short) in &abilities {
        if text.contains(long) {
            return Some(short.to_string());
        }
    }
    None
}

fn extract_duration(text: &str) -> Option<i32> {
    // "for 1 minute" → 10 turns, "until the end of its next turn" → 1
    if text.contains("end of its next turn") {
        return Some(1);
    }
    if text.contains("1 minute") {
        return Some(10);
    }
    if text.contains("1 hour") {
        return Some(600);
    }
    None
}

fn extract_area(text: &str) -> Option<(String, i32)> {
    // "15-foot cone", "60-foot line", "20-foot-radius sphere"
    let patterns = [
        ("cone", "cone"),
        ("line", "line"),
        ("sphere", "sphere"),
        ("cube", "cube"),
        ("cylinder", "cylinder"),
    ];

    for (keyword, shape) in &patterns {
        if text.contains(keyword) {
            // Find the number before "-foot"
            if let Some(ft_idx) = text.find("-foot") {
                // Look backwards for digits
                let before = &text[..ft_idx];
                let num_start = before
                    .rfind(|c: char| !c.is_ascii_digit())
                    .map(|i| i + 1)
                    .unwrap_or(0);
                if let Ok(size) = before[num_start..].parse::<i32>() {
                    return Some((shape.to_string(), size));
                }
            }
        }
    }
    None
}
