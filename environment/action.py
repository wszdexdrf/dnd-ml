from __future__ import annotations

import re
from dataclasses import dataclass

DEFAULT_MELEE_REACH = 5
DEFAULT_RANGED_RANGE_NORMAL = 80
DEFAULT_RANGED_RANGE_LONG = 320


@dataclass
class Action:
    name: str
    attack_type: str
    hit_bonus: int
    damage_formula: str
    damage_type: str

    # Reach and range (feet)
    reach: int = DEFAULT_MELEE_REACH
    range_normal: int | None = None
    range_long: int | None = None

    # Optional Attributes for Saving Throws
    save_dc: int | None = None
    save_stat: str | None = None
    save_condition: str | None = None
    save_damage_formula: str | None = None

    @property
    def is_melee(self) -> bool:
        """True if this action can be used as a melee attack."""
        return "mw" in self.attack_type or "ms" in self.attack_type

    @property
    def is_ranged(self) -> bool:
        """True if this action can be used as a ranged attack."""
        return "rw" in self.attack_type or "rs" in self.attack_type

    @classmethod
    def from_action_json(cls, action_dict: dict) -> Action:
        name = action_dict.get('name', 'Unknown Action')
        clean_name = re.sub(r'{@.*?}', '', name).strip()
        clean_name = re.sub(r'\s*\(.*?\)', '', clean_name).strip()

        entry_text = action_dict.get('entries', [''])[0]

        # --- 1. Base Attack Parsing ---
        atk_match = re.search(r'{@atk\s+([^}]+)}', entry_text)
        attack_type = atk_match.group(1) if atk_match else 'unknown'

        hit_match = re.search(r'{@hit\s+([^}]+)}', entry_text)
        hit_bonus = int(hit_match.group(1)) if hit_match else 0

        dmg_match = re.search(r'{@damage\s+([^}]+)}', entry_text)
        damage_formula = dmg_match.group(1) if dmg_match else '0'

        type_match = re.search(r'{@damage[^}]+}\)\s+(\w+)', entry_text)
        damage_type = type_match.group(1) if type_match else 'none'

        # --- 2. Reach and Range Parsing ---
        reach = DEFAULT_MELEE_REACH
        reach_match = re.search(r'reach\s+(\d+)\s+ft', entry_text)
        if reach_match:
            reach = int(reach_match.group(1))

        range_normal: int | None = None
        range_long: int | None = None
        range_match = re.search(r'range\s+(\d+)/(\d+)\s+ft', entry_text)
        if range_match:
            range_normal = int(range_match.group(1))
            range_long = int(range_match.group(2))
        elif "rw" in attack_type and not reach_match:
            # Pure ranged with no explicit range — use defaults
            range_normal = DEFAULT_RANGED_RANGE_NORMAL
            range_long = DEFAULT_RANGED_RANGE_LONG

        # --- 3. Saving Throw Parsing ---
        dc_match = re.search(r'{@dc\s+(\d+)}', entry_text)
        save_dc = int(dc_match.group(1)) if dc_match else None

        stat_match = re.search(r'{@dc\s+\d+}\s+(\w+)', entry_text)
        save_stat = stat_match.group(1).lower()[:3] if stat_match else None

        cond_match = re.search(r'{@condition\s+([^}]+)}', entry_text)
        save_condition = cond_match.group(1) if cond_match else None

        save_damage_formula = None
        if dc_match:
            text_after_dc = entry_text[dc_match.end():]
            save_dmg_match = re.search(r'{@damage\s+([^}]+)}', text_after_dc)
            save_damage_formula = save_dmg_match.group(1) if save_dmg_match else None

        return cls(
            name=clean_name,
            attack_type=attack_type,
            hit_bonus=hit_bonus,
            damage_formula=damage_formula,
            damage_type=damage_type,
            reach=reach,
            range_normal=range_normal,
            range_long=range_long,
            save_dc=save_dc,
            save_stat=save_stat,
            save_condition=save_condition,
            save_damage_formula=save_damage_formula,
        )
