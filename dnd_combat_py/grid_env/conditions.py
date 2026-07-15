"""D&D 5e condition rules — self-contained copy decoupled from legacy environment.

This is an intentional copy of ``environment/conditions.py``.  ``grid_env`` needs
it without depending on the legacy 1D engine, so we keep an independent version
here.  If you update one copy remember to mirror any mechanical changes to the
other until the legacy package is retired.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# `source` on ActiveCondition is duck-typed (any combatant-like object).  We
# alias Actor -> Any to avoid importing the legacy environment package.
Actor = Any


@dataclass(frozen=True)
class ConditionEffect:
    """Mechanical effects of a D&D 5e condition on combat."""

    prevents_actions: bool = False
    auto_fail_saves: tuple[str, ...] = ()
    attack_advantage: bool = False
    attack_disadvantage: bool = False
    attacked_advantage: bool = False
    attacked_disadvantage: bool = False
    save_disadvantage: tuple[str, ...] = ()
    cannot_attack_source: bool = False
    critical_if_hit: bool = False
    speed_zero: bool = False

    def describe(self) -> str:
        """Return a short human-readable summary of the mechanical effects."""
        parts = []
        if self.prevents_actions:
            parts.append("cannot take actions")
        if self.auto_fail_saves:
            stats = "/".join(s.upper() for s in self.auto_fail_saves)
            parts.append(f"auto-fails {stats} saves")
        if self.attack_advantage:
            parts.append("advantage on attacks")
        if self.attack_disadvantage:
            parts.append("disadvantage on attacks")
        if self.attacked_advantage:
            parts.append("attacks against have advantage")
        if self.attacked_disadvantage:
            parts.append("attacks against have disadvantage")
        if self.save_disadvantage:
            stats = "/".join(s.upper() for s in self.save_disadvantage)
            parts.append(f"disadvantage on {stats} saves")
        if self.cannot_attack_source:
            parts.append("cannot attack source")
        if self.critical_if_hit:
            parts.append("hits are critical")
        if self.speed_zero:
            parts.append("speed is 0")
        return "; ".join(parts) if parts else "no combat effect"


# Hardcoded mechanical effects derived from D&D 5e PHB rules.
# The conditionsdiseases.json only stores natural-language descriptions,
# so we encode the structured mechanics here.
CONDITION_EFFECTS: dict[str, ConditionEffect] = {
    "blinded": ConditionEffect(
        attack_disadvantage=True,
        attacked_advantage=True,
    ),
    "charmed": ConditionEffect(
        cannot_attack_source=True,
    ),
    "deafened": ConditionEffect(),  # No direct combat mechanical effect
    "exhaustion": ConditionEffect(
        # Simplified: treat as level 3 (disadvantage on attacks and saves)
        attack_disadvantage=True,
        save_disadvantage=("str", "dex", "con", "int", "wis", "cha"),
    ),
    "frightened": ConditionEffect(
        # Disadvantage on attacks and ability checks while source visible.
        # We assume source always visible in 1v1 combat.
        attack_disadvantage=True,
    ),
    "grappled": ConditionEffect(
        speed_zero=True,
    ),
    "incapacitated": ConditionEffect(
        prevents_actions=True,
    ),
    "invisible": ConditionEffect(
        attack_advantage=True,
        attacked_disadvantage=True,
    ),
    "paralyzed": ConditionEffect(
        prevents_actions=True,
        auto_fail_saves=("str", "dex"),
        attacked_advantage=True,
        critical_if_hit=True,
    ),
    "petrified": ConditionEffect(
        prevents_actions=True,
        auto_fail_saves=("str", "dex"),
        attacked_advantage=True,
    ),
    "poisoned": ConditionEffect(
        attack_disadvantage=True,
    ),
    "prone": ConditionEffect(
        # Prone attack effects are distance-dependent:
        # - Within 5 ft: attacks against have advantage
        # - Beyond 5 ft: attacks against have DISADVANTAGE
        # - Creature's own attacks always have disadvantage
        # The attacked_advantage/disadvantage is handled in the action resolver
        # based on distance, NOT here. Only self-attack penalty is static.
        attack_disadvantage=True,
    ),
    "restrained": ConditionEffect(
        attack_disadvantage=True,
        attacked_advantage=True,
        save_disadvantage=("dex",),
        speed_zero=True,
    ),
    "stunned": ConditionEffect(
        prevents_actions=True,
        auto_fail_saves=("str", "dex"),
        attacked_advantage=True,
    ),
    "unconscious": ConditionEffect(
        prevents_actions=True,
        auto_fail_saves=("str", "dex"),
        attacked_advantage=True,
        critical_if_hit=True,
    ),
}


@dataclass
class ActiveCondition:
    """A condition currently applied to an actor."""

    name: str
    source: Actor | None = None
    duration: int | None = None  # None = permanent until removed; int = turns remaining

    def tick(self) -> bool:
        """Decrement duration. Returns True if the condition has expired."""
        if self.duration is None:
            return False
        self.duration -= 1
        return self.duration <= 0


class ConditionTracker:
    """Manages active conditions on a single actor."""

    def __init__(self) -> None:
        self.active_conditions: list[ActiveCondition] = []

    def add(self, name: str, source: Actor | None = None, duration: int | None = None) -> None:
        """Add a condition. Does not check immunity (caller should check)."""
        # Don't stack the same condition
        if self.has(name):
            return
        self.active_conditions.append(ActiveCondition(name=name, source=source, duration=duration))

    def remove(self, name: str) -> None:
        """Remove a condition by name."""
        self.active_conditions = [c for c in self.active_conditions if c.name != name]

    def has(self, name: str) -> bool:
        """Check if a condition is currently active."""
        return any(c.name == name for c in self.active_conditions)

    def get_source(self, name: str) -> Actor | None:
        """Get the source actor of a condition."""
        for c in self.active_conditions:
            if c.name == name:
                return c.source
        return None

    def tick(self) -> list[str]:
        """Tick all conditions. Returns names of expired conditions that were removed."""
        expired = []
        remaining = []
        for condition in self.active_conditions:
            if condition.tick():
                expired.append(condition.name)
            else:
                remaining.append(condition)
        self.active_conditions = remaining
        return expired

    def clear(self) -> None:
        """Remove all conditions."""
        self.active_conditions = []

    def prevents_actions(self) -> bool:
        """Check if any active condition prevents taking actions."""
        for c in self.active_conditions:
            effect = CONDITION_EFFECTS.get(c.name)
            if effect and effect.prevents_actions:
                return True
        return False

    def auto_fails_save(self, stat: str) -> bool:
        """Check if any active condition causes auto-failure on a save for the given stat."""
        for c in self.active_conditions:
            effect = CONDITION_EFFECTS.get(c.name)
            if effect and stat in effect.auto_fail_saves:
                return True
        return False

    def get_attack_modifiers(self) -> tuple[bool, bool]:
        """Get (has_advantage, has_disadvantage) for this actor's attack rolls.

        Multiple sources of the same type still count as one.
        If both advantage and disadvantage are present, they cancel.
        """
        has_adv = False
        has_disadv = False
        for c in self.active_conditions:
            effect = CONDITION_EFFECTS.get(c.name)
            if effect:
                if effect.attack_advantage:
                    has_adv = True
                if effect.attack_disadvantage:
                    has_disadv = True
        return has_adv, has_disadv

    def get_attacked_modifiers(self, distance: int = 5) -> tuple[bool, bool]:
        """Get (has_advantage, has_disadvantage) for attacks made AGAINST this actor.

        Returns from the perspective of the attacker targeting this actor.
        Distance matters for prone: within 5 ft = advantage, beyond 5 ft = disadvantage.
        """
        has_adv = False
        has_disadv = False
        for c in self.active_conditions:
            effect = CONDITION_EFFECTS.get(c.name)
            if not effect:
                continue

            if c.name == "prone":
                # Prone is distance-dependent
                if distance <= 5:
                    has_adv = True
                else:
                    has_disadv = True
            else:
                if effect.attacked_advantage:
                    has_adv = True
                if effect.attacked_disadvantage:
                    has_disadv = True
        return has_adv, has_disadv

    def get_save_disadvantage(self, stat: str) -> bool:
        """Check if any condition imposes disadvantage on a save for the given stat."""
        for c in self.active_conditions:
            effect = CONDITION_EFFECTS.get(c.name)
            if effect and stat in effect.save_disadvantage:
                return True
        return False

    def is_critical_if_hit(self) -> bool:
        """Check if hits against this actor are automatically critical (e.g., paralyzed)."""
        for c in self.active_conditions:
            effect = CONDITION_EFFECTS.get(c.name)
            if effect and effect.critical_if_hit:
                return True
        return False

    def cannot_attack(self, target: object) -> bool:
        """Check if the charmed condition prevents attacking a specific target."""
        if not self.has("charmed"):
            return False
        source = self.get_source("charmed")
        return source is target

    def get_effective_speed(self, base_speed: int) -> int:
        """Return effective speed: 0 if any condition sets speed to zero."""
        for c in self.active_conditions:
            effect = CONDITION_EFFECTS.get(c.name)
            if effect and effect.speed_zero:
                return 0
        return base_speed
