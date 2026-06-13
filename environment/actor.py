from __future__ import annotations

import contextlib
import math
import re
from dataclasses import dataclass, field

from environment.action import Action
from environment.conditions import ConditionTracker

DEFAULT_SPEED = 30


@dataclass
class Actor:
    name: str
    hp: int
    ac: int
    stats: dict  # 'str', 'dex', 'con', 'int', 'wis', 'cha'
    level: int  # CR for monsters, character level for PCs
    actions: list  # List of Action objects
    type: str  # 'humanoid', 'beast', etc.
    skills: dict  # 'stealth': 5, etc.
    saves: dict  # 'dex': '+5', etc.
    speed: int = DEFAULT_SPEED
    condition_immunities: list = field(default_factory=list)

    # Mutable combat state (initialized in __post_init__)
    current_hp: int = field(init=False, default=0)
    condition_tracker: ConditionTracker = field(init=False, default_factory=ConditionTracker)

    def __post_init__(self) -> None:
        self.current_hp = self.hp
        self.condition_tracker = ConditionTracker()

    @classmethod
    def from_monster_json(cls, monster_json: dict) -> Actor:
        # Parse speed: take the fastest movement mode
        speed_data = monster_json.get('speed', {})
        if isinstance(speed_data, dict):
            numeric_speeds = [
                v for v in speed_data.values() if isinstance(v, (int, float))
            ]
            speed = int(max(numeric_speeds)) if numeric_speeds else DEFAULT_SPEED
        else:
            speed = DEFAULT_SPEED

        actor = cls(
            name=monster_json['name'],
            hp=monster_json['hp'].get('average', 0),
            ac=monster_json['ac'][0]['ac'] if isinstance(monster_json['ac'][0], dict) else monster_json['ac'][0],
            stats={
                'str': monster_json.get('str', 10),
                'dex': monster_json.get('dex', 10),
                'con': monster_json.get('con', 10),
                'int': monster_json.get('int', 10),
                'wis': monster_json.get('wis', 10),
                'cha': monster_json.get('cha', 10)
            },
            level=monster_json['cr'],
            actions=[],
            type=monster_json['type'].get('type', 'unknown') if isinstance(monster_json['type'], dict) else monster_json['type'],
            skills=monster_json.get('skill', {}),
            saves=monster_json.get('save', {}),
            speed=speed,
            condition_immunities=monster_json.get('conditionImmune', []),
        )
        # Map actions
        actor.actions = []
        actions = monster_json.get('action', [])
        for action_json in actions:
            action = Action.from_action_json(action_json)
            actor.actions.append(action)
        return actor

    def get_stat_modifier(self, stat_name: str) -> int:
        """Calculate the ability modifier for a given stat."""
        stat_value = self.stats.get(stat_name, 10)
        return math.floor((stat_value - 10) / 2)

    def get_save_modifier(self, stat: str) -> int:
        """Get saving throw modifier. Uses proficient save if available, else raw stat modifier."""
        if stat in self.saves:
            val = self.saves[stat]
            if isinstance(val, str):
                return int(val.replace('+', ''))
            return int(val)
        return self.get_stat_modifier(stat)

    def get_effective_speed(self) -> int:
        """Base speed modified by conditions (0 if grappled/restrained)."""
        return self.condition_tracker.get_effective_speed(self.speed)

    def get_best_melee_action(self) -> Action | None:
        """Return the melee action with highest average damage (for opportunity attacks)."""
        best: Action | None = None
        best_score = -1.0
        for action in self.actions:
            if not action.is_melee:
                continue
            if action.name.lower() == "multiattack":
                continue
            if action.hit_bonus == 0 and action.save_dc is None:
                continue
            score = _estimate_average_damage(action)
            if score > best_score:
                best_score = score
                best = action
        return best

    def take_damage(self, amount: int) -> None:
        """Apply damage, clamping HP to 0."""
        self.current_hp = max(0, self.current_hp - amount)

    def apply_condition(self, name: str, source: Actor | None = None, duration: int | None = None) -> bool:
        """Apply a condition. Returns False if the actor is immune."""
        if self.is_immune_to_condition(name):
            return False
        self.condition_tracker.add(name, source=source, duration=duration)
        return True

    def remove_condition(self, name: str) -> None:
        """Remove a condition."""
        self.condition_tracker.remove(name)

    def has_condition(self, name: str) -> bool:
        """Check if actor currently has a condition."""
        return self.condition_tracker.has(name)

    def is_immune_to_condition(self, name: str) -> bool:
        """Check if the actor is immune to a given condition."""
        return name.lower() in [c.lower() for c in self.condition_immunities]

    def reset_for_combat(self) -> None:
        """Reset to full HP and clear all conditions."""
        self.current_hp = self.hp
        self.condition_tracker.clear()


def _estimate_average_damage(action: Action) -> float:
    """Rough estimate of average damage for ranking opportunity attack weapons."""
    total = 0.0
    formula = action.damage_formula
    if not formula or formula == '0':
        return 0.0

    parts = re.split(r'\s*([+-])\s*', formula.strip())
    sign = 1.0
    for part in parts:
        part = part.strip()
        if part == '+':
            sign = 1.0
            continue
        elif part == '-':
            sign = -1.0
            continue
        elif not part:
            continue

        dice_match = re.match(r'^(\d+)d(\d+)$', part)
        if dice_match:
            num_dice = int(dice_match.group(1))
            die_size = int(dice_match.group(2))
            total += sign * num_dice * (die_size + 1) / 2.0
        else:
            with contextlib.suppress(ValueError):
                total += sign * float(part)
        sign = 1.0
    return total
