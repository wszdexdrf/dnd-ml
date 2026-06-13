mod monster;

use monster::Bestiary;
use std::fs;
use std::time::Instant;

fn main() {
    let path = "../5etools-src/data/bestiary/bestiary-mm.json";
    let data = fs::read_to_string(path).expect("Failed to read bestiary file");

    // Benchmark: deserialize 1000 times
    let start = Instant::now();
    let iterations = 1000;
    let mut bestiary: Option<Bestiary> = None;
    for _ in 0..iterations {
        bestiary = Some(serde_json::from_str(&data).unwrap_or_else(|e| {
            eprintln!("Deserialization error: {}", e);
            std::process::exit(1);
        }));
    }
    let elapsed = start.elapsed();
    let bestiary = bestiary.unwrap();

    println!("Successfully loaded {} monsters", bestiary.monster.len());
    println!(
        "Deserialized {} times in {:.2?} ({:.2?} per iteration)",
        iterations,
        elapsed,
        elapsed / iterations,
    );

    // Sanity checks
    for m in &bestiary.monster {
        // Check HP makes sense
        assert!(m.hp.average > 0 || m.name == "Shrieker", "{} has 0 hp", m.name);

        // Check stats are in valid D&D range (1-30)
        assert!(m.stats.str >= 1 && m.stats.str <= 30, "{} has invalid str: {}", m.name, m.stats.str);
        assert!(m.stats.dex >= 1 && m.stats.dex <= 30, "{} has invalid dex: {}", m.name, m.stats.dex);
        assert!(m.stats.con >= 1 && m.stats.con <= 30, "{} has invalid con: {}", m.name, m.stats.con);
        assert!(m.stats.int >= 1 && m.stats.int <= 30, "{} has invalid int: {}", m.name, m.stats.int);
        assert!(m.stats.wis >= 1 && m.stats.wis <= 30, "{} has invalid wis: {}", m.name, m.stats.wis);
        assert!(m.stats.cha >= 1 && m.stats.cha <= 30, "{} has invalid cha: {}", m.name, m.stats.cha);

        // Check AC is reasonable
        assert!(!m.ac.is_empty(), "{} has no AC entries", m.name);

        // Check size is non-empty
        assert!(!m.size.is_empty(), "{} has no size", m.name);
    }

    println!("All sanity checks passed!");

    // Print a sample monster
    let sample = bestiary.monster.iter().find(|m| m.name == "Goblin").unwrap();
    println!("\nSample: {:#?}", sample);
}
