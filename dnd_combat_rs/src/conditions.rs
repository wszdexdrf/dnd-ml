//! Condition effects and tracking for D&D 5e.
//!
//! Conditions modify combat mechanics (advantage/disadvantage, speed, saves).
//! The `ConditionTracker` manages active conditions with durations.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::LazyLock;

/// Mechanical effects of a D&D 5e condition on combat.
#[derive(Debug, Clone)]
pub struct ConditionEffect {
    pub prevents_actions: bool,
    pub auto_fail_saves: &'static [&'static str],
    pub attack_advantage: bool,
    pub attack_disadvantage: bool,
    pub attacked_advantage: bool,
    pub attacked_disadvantage: bool,
    pub save_disadvantage: &'static [&'static str],
    pub cannot_attack_source: bool,
    pub critical_if_hit: bool,
    pub speed_zero: bool,
}

impl ConditionEffect {
    const fn new() -> Self {
        Self {
            prevents_actions: false,
            auto_fail_saves: &[],
            attack_advantage: false,
            attack_disadvantage: false,
            attacked_advantage: false,
            attacked_disadvantage: false,
            save_disadvantage: &[],
            cannot_attack_source: false,
            critical_if_hit: false,
            speed_zero: false,
        }
    }

    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if self.prevents_actions {
            parts.push("cannot take actions".to_string());
        }
        if !self.auto_fail_saves.is_empty() {
            let stats: String = self
                .auto_fail_saves
                .iter()
                .map(|s| s.to_uppercase())
                .collect::<Vec<_>>()
                .join("/");
            parts.push(format!("auto-fails {stats} saves"));
        }
        if self.attack_advantage {
            parts.push("advantage on attacks".to_string());
        }
        if self.attack_disadvantage {
            parts.push("disadvantage on attacks".to_string());
        }
        if self.attacked_advantage {
            parts.push("attacks against have advantage".to_string());
        }
        if self.attacked_disadvantage {
            parts.push("attacks against have disadvantage".to_string());
        }
        if !self.save_disadvantage.is_empty() {
            let stats: String = self
                .save_disadvantage
                .iter()
                .map(|s| s.to_uppercase())
                .collect::<Vec<_>>()
                .join("/");
            parts.push(format!("disadvantage on {stats} saves"));
        }
        if self.cannot_attack_source {
            parts.push("cannot attack source".to_string());
        }
        if self.critical_if_hit {
            parts.push("hits are critical".to_string());
        }
        if self.speed_zero {
            parts.push("speed is 0".to_string());
        }
        if parts.is_empty() {
            "no combat effect".to_string()
        } else {
            parts.join("; ")
        }
    }
}

/// Hardcoded mechanical effects derived from D&D 5e PHB rules.
pub static CONDITION_EFFECTS: LazyLock<HashMap<&'static str, ConditionEffect>> =
    LazyLock::new(|| {
        let mut m = HashMap::new();
        m.insert(
            "blinded",
            ConditionEffect {
                attack_disadvantage: true,
                attacked_advantage: true,
                ..ConditionEffect::new()
            },
        );
        m.insert(
            "charmed",
            ConditionEffect {
                cannot_attack_source: true,
                ..ConditionEffect::new()
            },
        );
        m.insert("deafened", ConditionEffect::new());
        m.insert(
            "exhaustion",
            ConditionEffect {
                attack_disadvantage: true,
                save_disadvantage: &["str", "dex", "con", "int", "wis", "cha"],
                ..ConditionEffect::new()
            },
        );
        m.insert(
            "frightened",
            ConditionEffect {
                attack_disadvantage: true,
                ..ConditionEffect::new()
            },
        );
        m.insert(
            "grappled",
            ConditionEffect {
                speed_zero: true,
                ..ConditionEffect::new()
            },
        );
        m.insert(
            "incapacitated",
            ConditionEffect {
                prevents_actions: true,
                ..ConditionEffect::new()
            },
        );
        m.insert(
            "invisible",
            ConditionEffect {
                attack_advantage: true,
                attacked_disadvantage: true,
                ..ConditionEffect::new()
            },
        );
        m.insert(
            "paralyzed",
            ConditionEffect {
                prevents_actions: true,
                auto_fail_saves: &["str", "dex"],
                attacked_advantage: true,
                critical_if_hit: true,
                ..ConditionEffect::new()
            },
        );
        m.insert(
            "petrified",
            ConditionEffect {
                prevents_actions: true,
                auto_fail_saves: &["str", "dex"],
                attacked_advantage: true,
                ..ConditionEffect::new()
            },
        );
        m.insert(
            "poisoned",
            ConditionEffect {
                attack_disadvantage: true,
                ..ConditionEffect::new()
            },
        );
        m.insert(
            "prone",
            ConditionEffect {
                attack_disadvantage: true,
                ..ConditionEffect::new()
            },
        );
        m.insert(
            "restrained",
            ConditionEffect {
                attack_disadvantage: true,
                attacked_advantage: true,
                save_disadvantage: &["dex"],
                speed_zero: true,
                ..ConditionEffect::new()
            },
        );
        m.insert(
            "stunned",
            ConditionEffect {
                prevents_actions: true,
                auto_fail_saves: &["str", "dex"],
                attacked_advantage: true,
                ..ConditionEffect::new()
            },
        );
        m.insert(
            "unconscious",
            ConditionEffect {
                prevents_actions: true,
                auto_fail_saves: &["str", "dex"],
                attacked_advantage: true,
                critical_if_hit: true,
                ..ConditionEffect::new()
            },
        );
        m
    });

/// A condition currently applied to a combatant.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveCondition {
    pub name: String,
    /// CID of the source combatant (for charmed "cannot attack source" check).
    pub source: Option<String>,
    /// None = permanent until removed; Some(n) = n turns remaining.
    pub duration: Option<i32>,
}

impl ActiveCondition {
    /// Decrement duration. Returns true if the condition has expired.
    pub fn tick(&mut self) -> bool {
        if let Some(ref mut d) = self.duration {
            *d -= 1;
            *d <= 0
        } else {
            false
        }
    }
}

/// Manages active conditions on a single combatant.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ConditionTracker {
    pub active_conditions: Vec<ActiveCondition>,
}

impl ConditionTracker {
    pub fn new() -> Self {
        Self {
            active_conditions: Vec::new(),
        }
    }

    /// Add a condition. Does not check immunity (caller should check).
    /// Does not stack the same condition name.
    pub fn add(&mut self, name: &str, source: Option<String>, duration: Option<i32>) {
        if self.has(name) {
            return;
        }
        self.active_conditions.push(ActiveCondition {
            name: name.to_string(),
            source,
            duration,
        });
    }

    pub fn remove(&mut self, name: &str) {
        self.active_conditions.retain(|c| c.name != name);
    }

    pub fn has(&self, name: &str) -> bool {
        self.active_conditions.iter().any(|c| c.name == name)
    }

    pub fn get_source(&self, name: &str) -> Option<&str> {
        self.active_conditions
            .iter()
            .find(|c| c.name == name)
            .and_then(|c| c.source.as_deref())
    }

    /// Tick all conditions. Returns names of expired conditions that were removed.
    pub fn tick(&mut self) -> Vec<String> {
        let mut expired = Vec::new();
        let mut remaining = Vec::new();
        for mut cond in self.active_conditions.drain(..) {
            if cond.tick() {
                expired.push(cond.name);
            } else {
                remaining.push(cond);
            }
        }
        self.active_conditions = remaining;
        expired
    }

    pub fn clear(&mut self) {
        self.active_conditions.clear();
    }

    /// Check if any active condition prevents taking actions.
    pub fn prevents_actions(&self) -> bool {
        self.active_conditions.iter().any(|c| {
            CONDITION_EFFECTS
                .get(c.name.as_str())
                .is_some_and(|e| e.prevents_actions)
        })
    }

    /// Check if any active condition causes auto-failure on a save for the given stat.
    pub fn auto_fails_save(&self, stat: &str) -> bool {
        self.active_conditions.iter().any(|c| {
            CONDITION_EFFECTS
                .get(c.name.as_str())
                .is_some_and(|e| e.auto_fail_saves.contains(&stat))
        })
    }

    /// Get (has_advantage, has_disadvantage) for this actor's attack rolls.
    pub fn get_attack_modifiers(&self) -> (bool, bool) {
        let mut has_adv = false;
        let mut has_disadv = false;
        for c in &self.active_conditions {
            if let Some(effect) = CONDITION_EFFECTS.get(c.name.as_str()) {
                if effect.attack_advantage {
                    has_adv = true;
                }
                if effect.attack_disadvantage {
                    has_disadv = true;
                }
            }
        }
        (has_adv, has_disadv)
    }

    /// Get (has_advantage, has_disadvantage) for attacks made AGAINST this actor.
    /// Distance matters for prone: within 5ft = advantage, beyond = disadvantage.
    pub fn get_attacked_modifiers(&self, distance: i32) -> (bool, bool) {
        let mut has_adv = false;
        let mut has_disadv = false;
        for c in &self.active_conditions {
            if c.name == "prone" {
                if distance <= 5 {
                    has_adv = true;
                } else {
                    has_disadv = true;
                }
            } else if let Some(effect) = CONDITION_EFFECTS.get(c.name.as_str()) {
                if effect.attacked_advantage {
                    has_adv = true;
                }
                if effect.attacked_disadvantage {
                    has_disadv = true;
                }
            }
        }
        (has_adv, has_disadv)
    }

    /// Check if any condition imposes disadvantage on a save for the given stat.
    pub fn get_save_disadvantage(&self, stat: &str) -> bool {
        self.active_conditions.iter().any(|c| {
            CONDITION_EFFECTS
                .get(c.name.as_str())
                .is_some_and(|e| e.save_disadvantage.contains(&stat))
        })
    }

    /// Check if hits against this actor are automatically critical.
    pub fn is_critical_if_hit(&self) -> bool {
        self.active_conditions.iter().any(|c| {
            CONDITION_EFFECTS
                .get(c.name.as_str())
                .is_some_and(|e| e.critical_if_hit)
        })
    }

    /// Check if charmed condition prevents attacking a specific target.
    pub fn cannot_attack(&self, target_cid: &str) -> bool {
        if !self.has("charmed") {
            return false;
        }
        self.get_source("charmed") == Some(target_cid)
    }

    /// Return effective speed: 0 if any condition sets speed to zero.
    pub fn get_effective_speed(&self, base_speed: i32) -> i32 {
        for c in &self.active_conditions {
            if let Some(effect) = CONDITION_EFFECTS.get(c.name.as_str()) {
                if effect.speed_zero {
                    return 0;
                }
            }
        }
        base_speed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_condition_no_stack() {
        let mut tracker = ConditionTracker::new();
        tracker.add("blinded", None, None);
        tracker.add("blinded", None, None);
        assert_eq!(tracker.active_conditions.len(), 1);
    }

    #[test]
    fn test_tick_expiry() {
        let mut tracker = ConditionTracker::new();
        tracker.add("poisoned", None, Some(2));
        assert!(tracker.has("poisoned"));
        let expired = tracker.tick();
        assert!(expired.is_empty());
        assert!(tracker.has("poisoned"));
        let expired = tracker.tick();
        assert_eq!(expired, vec!["poisoned"]);
        assert!(!tracker.has("poisoned"));
    }

    #[test]
    fn test_permanent_condition() {
        let mut tracker = ConditionTracker::new();
        tracker.add("grappled", None, None);
        for _ in 0..10 {
            let expired = tracker.tick();
            assert!(expired.is_empty());
        }
        assert!(tracker.has("grappled"));
    }

    #[test]
    fn test_prevents_actions() {
        let mut tracker = ConditionTracker::new();
        assert!(!tracker.prevents_actions());
        tracker.add("paralyzed", None, None);
        assert!(tracker.prevents_actions());
    }

    #[test]
    fn test_prone_distance_dependent() {
        let mut tracker = ConditionTracker::new();
        tracker.add("prone", None, None);
        let (adv, disadv) = tracker.get_attacked_modifiers(5);
        assert!(adv);
        assert!(!disadv);
        let (adv, disadv) = tracker.get_attacked_modifiers(10);
        assert!(!adv);
        assert!(disadv);
    }

    #[test]
    fn test_effective_speed() {
        let mut tracker = ConditionTracker::new();
        assert_eq!(tracker.get_effective_speed(30), 30);
        tracker.add("grappled", None, None);
        assert_eq!(tracker.get_effective_speed(30), 0);
    }
}
