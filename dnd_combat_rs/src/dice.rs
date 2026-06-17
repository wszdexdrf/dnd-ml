//! Dice primitives. Every random draw goes through a seeded RNG held in the
//! game state, so episodes are fully reproducible from a serialized scenario.

use rand::Rng;

/// Roll a d20. Advantage and disadvantage cancel to a flat roll (5e rule:
/// you never roll more than two dice regardless of how many sources apply).
pub fn roll_d20(rng: &mut impl Rng, advantage: bool, disadvantage: bool) -> i32 {
    if advantage == disadvantage {
        rng.gen_range(1..=20)
    } else {
        let a = rng.gen_range(1..=20);
        let b = rng.gen_range(1..=20);
        if advantage { a.max(b) } else { a.min(b) }
    }
}

/// Parse "NdS" into (N, S). Returns None if not a dice expression.
fn parse_dice(term: &str) -> Option<(i32, i32)> {
    let d_pos = term.find('d')?;
    let num: i32 = term[..d_pos].parse().ok()?;
    let size: i32 = term[d_pos + 1..].parse().ok()?;
    Some((num, size))
}

/// Iterate (sign, term) pairs from a dice formula like "2d6 + 5" or "3d10-1".
fn iter_terms(formula: &str) -> Vec<(i32, String)> {
    let mut result = Vec::new();
    let mut sign = 1i32;
    let mut current = String::new();

    for ch in formula.trim().chars() {
        match ch {
            '+' | '-' => {
                let trimmed = current.trim().to_string();
                if !trimmed.is_empty() {
                    result.push((sign, trimmed));
                }
                current.clear();
                sign = if ch == '+' { 1 } else { -1 };
            }
            ' ' => {
                // skip whitespace within terms
                if !current.trim().is_empty() {
                    current.push(ch);
                }
            }
            _ => current.push(ch),
        }
    }
    let trimmed = current.trim().to_string();
    if !trimmed.is_empty() {
        result.push((sign, trimmed));
    }
    result
}

/// Roll a damage formula. On a critical hit only the dice are doubled, not
/// the flat modifier (5e). Negative results clamp to 0.
pub fn roll_damage(rng: &mut impl Rng, formula: Option<&str>, critical: bool) -> i32 {
    let formula = match formula {
        Some(f) if !f.is_empty() && f != "0" => f,
        _ => return 0,
    };

    let mut total = 0i32;
    for (sign, term) in iter_terms(formula) {
        if let Some((num, size)) = parse_dice(&term) {
            let rolls = if critical { num * 2 } else { num };
            let sum: i32 = (0..rolls).map(|_| rng.gen_range(1..=size)).sum();
            total += sign * sum;
        } else if let Ok(val) = term.parse::<i32>() {
            total += sign * val;
        }
    }
    total.max(0)
}

/// Expected value of a damage formula. Used by the utility opponent and for
/// target-priority heuristics (no RNG).
pub fn average_damage(formula: Option<&str>) -> f64 {
    let formula = match formula {
        Some(f) if !f.is_empty() && f != "0" => f,
        _ => return 0.0,
    };

    let mut total = 0.0f64;
    for (sign, term) in iter_terms(formula) {
        if let Some((num, size)) = parse_dice(&term) {
            total += sign as f64 * num as f64 * (size as f64 + 1.0) / 2.0;
        } else if let Ok(val) = term.parse::<f64>() {
            total += sign as f64 * val;
        }
    }
    total.max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    #[test]
    fn test_average_damage_simple() {
        assert!((average_damage(Some("2d6+5")) - 12.0).abs() < 0.001);
        assert!((average_damage(Some("1d8")) - 4.5).abs() < 0.001);
        assert!((average_damage(Some("3d10-1")) - 15.5).abs() < 0.001);
    }

    #[test]
    fn test_average_damage_with_spaces() {
        assert!((average_damage(Some("2d6 + 5")) - 12.0).abs() < 0.001);
        assert!((average_damage(Some("3d10 - 1")) - 15.5).abs() < 0.001);
    }

    #[test]
    fn test_average_damage_edge_cases() {
        assert_eq!(average_damage(None), 0.0);
        assert_eq!(average_damage(Some("")), 0.0);
        assert_eq!(average_damage(Some("0")), 0.0);
    }

    #[test]
    fn test_roll_d20_advantage() {
        let mut rng = SmallRng::seed_from_u64(42);
        for _ in 0..100 {
            let roll = roll_d20(&mut rng, true, false);
            assert!((1..=20).contains(&roll));
        }
    }

    #[test]
    fn test_roll_d20_disadvantage() {
        let mut rng = SmallRng::seed_from_u64(42);
        for _ in 0..100 {
            let roll = roll_d20(&mut rng, false, true);
            assert!((1..=20).contains(&roll));
        }
    }

    #[test]
    fn test_roll_d20_both_cancel() {
        let mut rng1 = SmallRng::seed_from_u64(99);
        let mut rng2 = SmallRng::seed_from_u64(99);
        for _ in 0..50 {
            let flat = roll_d20(&mut rng1, false, false);
            let both = roll_d20(&mut rng2, true, true);
            assert_eq!(flat, both);
        }
    }

    #[test]
    fn test_roll_damage_noncrit() {
        let mut rng = SmallRng::seed_from_u64(7);
        let dmg = roll_damage(&mut rng, Some("2d6+5"), false);
        assert!(dmg >= 7 && dmg <= 17);
    }

    #[test]
    fn test_roll_damage_crit_doubles_dice() {
        let mut rng = SmallRng::seed_from_u64(7);
        let dmg = roll_damage(&mut rng, Some("2d6+5"), true);
        assert!(dmg >= 9 && dmg <= 29);
    }

    #[test]
    fn test_roll_damage_clamps_to_zero() {
        let mut rng = SmallRng::seed_from_u64(0);
        let dmg = roll_damage(&mut rng, Some("1d4-100"), false);
        assert_eq!(dmg, 0);
    }

    #[test]
    fn test_parse_dice() {
        assert_eq!(parse_dice("2d6"), Some((2, 6)));
        assert_eq!(parse_dice("1d20"), Some((1, 20)));
        assert_eq!(parse_dice("10d10"), Some((10, 10)));
        assert_eq!(parse_dice("5"), None);
        assert_eq!(parse_dice("abc"), None);
    }
}
