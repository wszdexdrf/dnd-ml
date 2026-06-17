//! Bestiary extraction tool.
//!
//! Reads 5etools bestiary JSON files, filters to monsters whose actions parse
//! successfully, strips irrelevant fields, and outputs a compressed JSON file.
//!
//! Usage: cargo run --bin extract_bestiary -- <5etools-data-dir> <output-path>
//!
//! Example:
//!   cargo run --bin extract_bestiary -- ../5etools-src/data/bestiary assets/bestiary.json.gz

use std::env;
use std::fs;
use std::io::Write;
use std::path::Path;

use flate2::write::GzEncoder;
use flate2::Compression;
use serde_json::{json, Value};

use dnd_combat::compiler::compile_statblock;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: {} <5etools-bestiary-dir> <output-path>", args[0]);
        eprintln!("Example: {} ../5etools-src/data/bestiary assets/bestiary.json.gz", args[0]);
        std::process::exit(1);
    }

    let input_dir = &args[1];
    let output_path = &args[2];

    eprintln!("Scanning bestiary files in: {}", input_dir);

    let mut all_monsters: Vec<Value> = Vec::new();
    let mut total_parsed = 0usize;
    let mut total_skipped = 0usize;

    // Read all bestiary-*.json files
    let entries: Vec<_> = fs::read_dir(input_dir)
        .expect("Failed to read bestiary directory")
        .filter_map(|e| e.ok())
        .filter(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            name.starts_with("bestiary-") && name.ends_with(".json") && !name.contains("fluff")
        })
        .collect();

    eprintln!("Found {} bestiary files", entries.len());

    for entry in &entries {
        let path = entry.path();
        let content = match fs::read_to_string(&path) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("  Skipping {:?}: {}", path.file_name(), e);
                continue;
            }
        };

        let data: Value = match serde_json::from_str(&content) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("  Skipping {:?}: parse error: {}", path.file_name(), e);
                continue;
            }
        };

        let monsters = match data.get("monster").and_then(|v| v.as_array()) {
            Some(arr) => arr,
            None => continue,
        };

        let source = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .strip_prefix("bestiary-")
            .unwrap_or("");

        for monster in monsters {
            // Skip _copy entries (variants that reference other monsters)
            if monster.get("_copy").is_some() {
                total_skipped += 1;
                continue;
            }

            // Compile and check if it has usable actions
            let statblock = compile_statblock(monster);
            let has_usable_actions = statblock.actions.iter().any(|a| a.parse_ok);
            if !has_usable_actions {
                total_skipped += 1;
                continue;
            }

            // Extract minimal data needed for the combat engine
            if let Some(stripped) = strip_monster(monster, source) {
                all_monsters.push(stripped);
                total_parsed += 1;
            } else {
                total_skipped += 1;
            }
        }
    }

    // Sort by CR then name for consistent output
    all_monsters.sort_by(|a, b| {
        let cr_a = a.get("cr").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let cr_b = b.get("cr").and_then(|v| v.as_f64()).unwrap_or(0.0);
        cr_a.partial_cmp(&cr_b)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                let name_a = a.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let name_b = b.get("name").and_then(|v| v.as_str()).unwrap_or("");
                name_a.cmp(name_b)
            })
    });

    // Deduplicate by name (keep first occurrence per name for monsters that appear
    // in multiple sources)
    let mut seen_names: std::collections::HashSet<String> = std::collections::HashSet::new();
    all_monsters.retain(|m| {
        let name = m.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
        seen_names.insert(name)
    });

    eprintln!(
        "Extracted {} monsters ({} skipped, {} unique after dedup)",
        total_parsed,
        total_skipped,
        all_monsters.len()
    );

    // Write output
    let json_output = serde_json::to_string(&all_monsters).expect("JSON serialization failed");
    let raw_size = json_output.len();

    // Ensure output directory exists
    if let Some(parent) = Path::new(output_path).parent() {
        fs::create_dir_all(parent).ok();
    }

    if output_path.ends_with(".gz") {
        let file = fs::File::create(output_path).expect("Failed to create output file");
        let mut encoder = GzEncoder::new(file, Compression::best());
        encoder
            .write_all(json_output.as_bytes())
            .expect("Failed to write gzipped output");
        encoder.finish().expect("Failed to finish gzip");

        let gz_size = fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
        eprintln!(
            "Written to: {} ({} KiB raw → {} KiB gzipped, {:.0}% compression)",
            output_path,
            raw_size / 1024,
            gz_size / 1024,
            (1.0 - gz_size as f64 / raw_size as f64) * 100.0
        );
    } else {
        fs::write(output_path, &json_output).expect("Failed to write output");
        eprintln!("Written to: {} ({} KiB)", output_path, raw_size / 1024);
    }
}

/// Strip a monster JSON to only the fields needed for combat.
fn strip_monster(monster: &Value, source: &str) -> Option<Value> {
    let name = monster.get("name")?.as_str()?;
    // Ensure it has HP (required for combat)
    monster
        .get("hp")
        .and_then(|hp| hp.get("average"))
        .and_then(|v| v.as_i64())?;

    let cr_val = parse_cr_value(monster);
    let size = monster
        .get("size")
        .and_then(|v| {
            if let Some(arr) = v.as_array() {
                arr.first().and_then(|s| s.as_str())
            } else {
                v.as_str()
            }
        })
        .unwrap_or("M");

    let creature_type = monster
        .get("type")
        .and_then(|t| {
            if let Some(s) = t.as_str() {
                Some(s.to_string())
            } else {
                t.get("type").and_then(|v| v.as_str()).map(|s| s.to_string())
            }
        })
        .unwrap_or_else(|| "unknown".to_string());

    let mut stripped = json!({
        "name": name,
        "source": source,
        "size": [size],
        "type": creature_type,
        "cr": cr_val,
        "hp": monster.get("hp"),
        "ac": monster.get("ac"),
        "speed": monster.get("speed"),
        "str": monster.get("str").and_then(|v| v.as_i64()).unwrap_or(10),
        "dex": monster.get("dex").and_then(|v| v.as_i64()).unwrap_or(10),
        "con": monster.get("con").and_then(|v| v.as_i64()).unwrap_or(10),
        "int": monster.get("int").and_then(|v| v.as_i64()).unwrap_or(10),
        "wis": monster.get("wis").and_then(|v| v.as_i64()).unwrap_or(10),
        "cha": monster.get("cha").and_then(|v| v.as_i64()).unwrap_or(10),
    });

    // Optional fields — only include if present
    if let Some(save) = monster.get("save") {
        stripped["save"] = save.clone();
    }
    if let Some(actions) = monster.get("action") {
        stripped["action"] = actions.clone();
    }
    if let Some(legendary) = monster
        .get("legendaryActions")
        .or_else(|| monster.get("legendary"))
    {
        stripped["legendary"] = legendary.clone();
    }
    if let Some(traits) = monster.get("trait") {
        // Only keep legendary resistance traits
        if let Some(arr) = traits.as_array() {
            let lr_traits: Vec<&Value> = arr
                .iter()
                .filter(|t| {
                    t.get("name")
                        .and_then(|n| n.as_str())
                        .map(|n| n.to_lowercase().contains("legendary resistance"))
                        .unwrap_or(false)
                })
                .collect();
            if !lr_traits.is_empty() {
                stripped["trait"] = Value::Array(lr_traits.into_iter().cloned().collect());
            }
        }
    }
    if let Some(resist) = monster.get("resist") {
        stripped["resist"] = resist.clone();
    }
    if let Some(immune) = monster.get("immune") {
        stripped["immune"] = immune.clone();
    }
    if let Some(vuln) = monster.get("vulnerable") {
        stripped["vulnerable"] = vuln.clone();
    }
    if let Some(cond_immune) = monster.get("conditionImmune") {
        stripped["conditionImmune"] = cond_immune.clone();
    }

    Some(stripped)
}

fn parse_cr_value(monster: &Value) -> f64 {
    match monster.get("cr") {
        Some(v) => {
            if let Some(n) = v.as_f64() {
                n
            } else if let Some(s) = v.as_str() {
                parse_cr_str(s)
            } else if let Some(obj) = v.as_object() {
                obj.get("cr")
                    .and_then(|v| v.as_str())
                    .map(|s| parse_cr_str(s))
                    .unwrap_or(0.0)
            } else {
                0.0
            }
        }
        None => 0.0,
    }
}

fn parse_cr_str(s: &str) -> f64 {
    if let Some((num, den)) = s.split_once('/') {
        num.parse::<f64>().unwrap_or(0.0) / den.parse::<f64>().unwrap_or(1.0)
    } else {
        s.parse().unwrap_or(0.0)
    }
}
