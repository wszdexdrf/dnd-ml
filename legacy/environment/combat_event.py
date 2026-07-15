from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ScenarioType(Enum):
    ATTACK = "attack"
    SAVE = "save"
    ESCAPE = "escape"


@dataclass
class CombatEvent:
    """A fully resolved combat event with all data needed for prompt generation."""

    attacker_name: str
    target_name: str
    action_name: str
    scenario_type: ScenarioType
    target_ac: int
    target_modifiers: dict[str, int]
    hit_bonus: int
    save_dc: int | None
    save_stat: str | None
    target_modifier: int
    ground_truth: str
