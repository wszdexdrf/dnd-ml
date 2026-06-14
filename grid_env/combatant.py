"""Layer 1 (entities): a combatant on the grid.

State is Markov-sufficient and fully serializable: position + footprint, HP/temp
HP, resources (per-action uses & recharge readiness, legendary actions and
resistances remaining, reaction availability, concentration), a condition set,
and faction. Static stats (the compiled statblock, AC, saves, damage modifiers)
are carried alongside so a serialized combatant reconstructs without re-parsing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from environment.conditions import ConditionTracker
from grid_env.compiler import CompiledStatblock, compile_statblock

Cell = tuple[int, int]

SIZE_FOOTPRINT = {"T": 1, "S": 1, "M": 1, "L": 2, "H": 3, "G": 4}
DEFAULT_SPEED = 30


@dataclass
class Combatant:
    cid: str
    name: str
    faction: str
    max_hp: int
    ac: int
    stats: dict[str, int]
    speed: int
    size: str
    cr: float
    statblock: CompiledStatblock
    saves: dict[str, int] = field(default_factory=dict)
    damage_resist: set[str] = field(default_factory=set)
    damage_immune: set[str] = field(default_factory=set)
    damage_vuln: set[str] = field(default_factory=set)
    condition_immunities: list[str] = field(default_factory=list)

    # mutable combat state
    position: Cell = (0, 0)
    current_hp: int = field(default=0)
    temp_hp: int = 0
    reaction_used: bool = False
    concentrating_on: str | None = None
    legendary_actions_left: int = 0
    legendary_resist_left: int = 0
    action_uses: dict[str, int] = field(default_factory=dict)
    recharge_ready: dict[str, bool] = field(default_factory=dict)
    condition_tracker: ConditionTracker = field(default_factory=ConditionTracker)

    def __post_init__(self) -> None:
        if self.current_hp == 0:
            self.current_hp = self.max_hp
        self._init_resources()

    def _init_resources(self) -> None:
        for a in self.statblock.all_actions:
            if a.max_uses is not None and a.name not in self.action_uses:
                self.action_uses[a.name] = a.max_uses
            if a.recharge_min is not None and a.name not in self.recharge_ready:
                self.recharge_ready[a.name] = True
        if not self.legendary_actions_left:
            self.legendary_actions_left = self.statblock.legendary_action_budget
        if not self.legendary_resist_left:
            self.legendary_resist_left = self.statblock.legendary_resistances

    # -- geometry -----------------------------------------------------------

    @property
    def footprint(self) -> int:
        return SIZE_FOOTPRINT.get(self.size, 1)

    def occupied_cells(self, anchor: Cell | None = None) -> list[Cell]:
        ax, ay = anchor if anchor is not None else self.position
        d = self.footprint
        return [(ax + dx, ay + dy) for dx in range(d) for dy in range(d)]

    # -- stats --------------------------------------------------------------

    def mod(self, stat: str) -> int:
        return math.floor((self.stats.get(stat, 10) - 10) / 2)

    def save_mod(self, stat: str) -> int:
        return self.saves.get(stat, self.mod(stat))

    @property
    def is_alive(self) -> bool:
        return self.current_hp > 0

    # -- damage / healing ---------------------------------------------------

    def damage_multiplier(self, damage_type: str | None) -> float:
        dt = (damage_type or "").lower()
        if dt in self.damage_immune:
            return 0.0
        mult = 1.0
        if dt in self.damage_resist:
            mult *= 0.5
        if dt in self.damage_vuln:
            mult *= 2.0
        return mult

    def apply_damage(self, amount: int, damage_type: str | None = None) -> int:
        """Apply damage after resist/immune/vuln, draining temp HP first.
        Returns HP actually lost (for reward bookkeeping)."""
        dealt = int(amount * self.damage_multiplier(damage_type))
        if self.temp_hp > 0:
            absorbed = min(self.temp_hp, dealt)
            self.temp_hp -= absorbed
            dealt -= absorbed
        self.current_hp = max(0, self.current_hp - dealt)
        return dealt

    # -- conditions ---------------------------------------------------------

    def is_immune_to_condition(self, name: str) -> bool:
        return name.lower() in {c.lower() for c in self.condition_immunities}

    def apply_condition(self, name: str, source: Combatant | None = None, duration: int | None = None) -> bool:
        if self.is_immune_to_condition(name):
            return False
        self.condition_tracker.add(name, source=source, duration=duration)
        return True

    def has_condition(self, name: str) -> bool:
        return self.condition_tracker.has(name)

    def effective_speed(self) -> int:
        return self.condition_tracker.get_effective_speed(self.speed)

    def can_act(self) -> bool:
        return self.is_alive and not self.condition_tracker.prevents_actions()

    def reset_for_combat(self, position: Cell) -> None:
        self.position = position
        self.current_hp = self.max_hp
        self.temp_hp = 0
        self.reaction_used = False
        self.concentrating_on = None
        self.condition_tracker.clear()
        self.action_uses = {}
        self.recharge_ready = {}
        self.legendary_actions_left = 0
        self.legendary_resist_left = 0
        self._init_resources()

    # -- construction -------------------------------------------------------

    @classmethod
    def from_monster_json(
        cls, monster_json: dict, cid: str, faction: str, position: Cell = (0, 0)
    ) -> Combatant:
        size = monster_json.get("size", ["M"])
        size = size[0] if isinstance(size, list) and size else "M"

        speed_data = monster_json.get("speed", {})
        walk = speed_data.get("walk") if isinstance(speed_data, dict) else None
        if isinstance(walk, dict):
            walk = walk.get("number", DEFAULT_SPEED)
        if walk is None and isinstance(speed_data, dict):
            nums = [v.get("number", v) if isinstance(v, dict) else v for v in speed_data.values()]
            nums = [v for v in nums if isinstance(v, (int, float))]
            walk = max(nums) if nums else DEFAULT_SPEED
        speed = int(walk) if walk else DEFAULT_SPEED

        ac0 = monster_json["ac"][0]
        ac = ac0["ac"] if isinstance(ac0, dict) else ac0

        cr = monster_json.get("cr", 0)
        if isinstance(cr, dict):
            cr = cr.get("cr", 0)
        cr = _parse_cr(cr)

        saves = {}
        for stat, val in monster_json.get("save", {}).items():
            saves[stat[:3].lower()] = int(str(val).replace("+", "")) if val else 0

        return cls(
            cid=cid,
            name=monster_json["name"],
            faction=faction,
            max_hp=monster_json["hp"].get("average", 1),
            ac=ac,
            stats={s: monster_json.get(s, 10) for s in ("str", "dex", "con", "int", "wis", "cha")},
            speed=speed,
            size=size,
            cr=cr,
            statblock=compile_statblock(monster_json),
            saves=saves,
            damage_resist=_extract_damage_types(monster_json.get("resist", [])),
            damage_immune=_extract_damage_types(monster_json.get("immune", [])),
            damage_vuln=_extract_damage_types(monster_json.get("vulnerable", [])),
            condition_immunities=_extract_condition_immunities(monster_json.get("conditionImmune", [])),
            position=position,
        )

    # -- serialization ------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "cid": self.cid,
            "name": self.name,
            "faction": self.faction,
            "max_hp": self.max_hp,
            "ac": self.ac,
            "stats": dict(self.stats),
            "speed": self.speed,
            "size": self.size,
            "cr": self.cr,
            "statblock": self.statblock.to_dict(),
            "saves": dict(self.saves),
            "damage_resist": sorted(self.damage_resist),
            "damage_immune": sorted(self.damage_immune),
            "damage_vuln": sorted(self.damage_vuln),
            "condition_immunities": list(self.condition_immunities),
            "position": list(self.position),
            "current_hp": self.current_hp,
            "temp_hp": self.temp_hp,
            "reaction_used": self.reaction_used,
            "concentrating_on": self.concentrating_on,
            "legendary_actions_left": self.legendary_actions_left,
            "legendary_resist_left": self.legendary_resist_left,
            "action_uses": dict(self.action_uses),
            "recharge_ready": dict(self.recharge_ready),
            "conditions": [
                {"name": c.name, "duration": c.duration, "source": c.source.cid if c.source else None}
                for c in self.condition_tracker.active_conditions
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Combatant:
        c = cls(
            cid=data["cid"],
            name=data["name"],
            faction=data["faction"],
            max_hp=data["max_hp"],
            ac=data["ac"],
            stats=dict(data["stats"]),
            speed=data["speed"],
            size=data["size"],
            cr=data["cr"],
            statblock=CompiledStatblock.from_dict(data["statblock"]),
            saves=dict(data["saves"]),
            damage_resist=set(data["damage_resist"]),
            damage_immune=set(data["damage_immune"]),
            damage_vuln=set(data["damage_vuln"]),
            condition_immunities=list(data["condition_immunities"]),
            position=tuple(data["position"]),
            current_hp=data["current_hp"],
            temp_hp=data["temp_hp"],
            reaction_used=data["reaction_used"],
            concentrating_on=data["concentrating_on"],
            legendary_actions_left=data["legendary_actions_left"],
            legendary_resist_left=data["legendary_resist_left"],
            action_uses=dict(data["action_uses"]),
            recharge_ready=dict(data["recharge_ready"]),
        )
        # conditions restored without source links resolved (game relinks if needed)
        for cond in data.get("conditions", []):
            c.condition_tracker.add(cond["name"], source=None, duration=cond["duration"])
        return c


def _parse_cr(cr) -> float:
    if isinstance(cr, (int, float)):
        return float(cr)
    if isinstance(cr, str):
        if "/" in cr:
            num, den = cr.split("/")
            return float(num) / float(den)
        try:
            return float(cr)
        except ValueError:
            return 0.0
    return 0.0


def _extract_damage_types(entries) -> set[str]:
    """Flatten the possibly-nested resist/immune/vulnerable structure into a set
    of lower-cased damage type strings."""
    out: set[str] = set()

    def walk(item):
        if isinstance(item, str):
            out.add(item.lower())
        elif isinstance(item, dict):
            for key in ("resist", "immune", "vulnerable"):
                if key in item:
                    for sub in item[key]:
                        walk(sub)
        elif isinstance(item, list):
            for sub in item:
                walk(sub)

    walk(entries)
    return out


def _extract_condition_immunities(entries) -> list[str]:
    out: list[str] = []
    for item in entries:
        if isinstance(item, str):
            out.append(item.lower())
        elif isinstance(item, dict) and "conditionImmune" in item:
            out.extend(s.lower() for s in item["conditionImmune"] if isinstance(s, str))
    return out
