"""Layer 0: compile 5etools monster JSON into typed, executable actions.

Scalars parse trivially; the load-bearing mechanics live as tagged prose inside
``entries``. We parse the 5etools tag grammar:

    {@atk mw|rw|ms|rs}   attack kind (melee/ranged weapon/spell)
    {@hit N}             to-hit bonus
    {@h}                 marks the "Hit:" clause
    {@damage XdY+Z}      damage dice (type = following word)
    {@dc N}              save DC (ability named in adjacent text)
    {@recharge 5}        recharge on 5-6;  {@recharge} recharges on 6
    {@condition name}    rider effect, gated on hit/save

Multiattack and conditional ("if a creature...") clauses are free prose: we do a
best-effort parse and flag ``parse_ok=False`` so callers can train first on the
fully-parsing cohort (which is naturally difficulty-ordered).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum, StrEnum

DEFAULT_MELEE_REACH = 5
DEFAULT_RANGED_NORMAL = 60
DEFAULT_RANGED_LONG = 120


class Cost(StrEnum):
    ACTION = "action"
    BONUS = "bonus"
    REACTION = "reaction"
    LEGENDARY = "legendary"


class Targeting(StrEnum):
    SINGLE = "single"
    SELF = "self"
    AREA = "area"


@dataclass
class CompiledAction:
    name: str
    cost: Cost = Cost.ACTION
    legendary_cost: int = 1  # legendary actions consumed (>=1)

    # availability
    recharge_min: int | None = None  # e.g. 5 -> recharges on 5 or 6
    max_uses: int | None = None      # e.g. 3 for "3/Day"
    uses_period: str | None = None   # "day" | "recharge"

    # targeting / geometry
    targeting: Targeting = Targeting.SINGLE
    area_shape: str | None = None    # cone | line | cube | sphere | radius
    area_size: int | None = None     # feet
    attack_type: str | None = None   # mw | rw | ms | rs
    reach: int = DEFAULT_MELEE_REACH
    range_normal: int | None = None
    range_long: int | None = None

    # resolution
    to_hit: int | None = None
    save_ability: str | None = None
    save_dc: int | None = None
    save_half: bool = False          # half damage on a successful save

    # effects
    damage_formula: str | None = None
    damage_type: str | None = None
    condition: str | None = None
    condition_save_ends: bool = False

    # metadata
    is_multiattack: bool = False
    multiattack_text: str | None = None
    # alternative attack routines, each an ordered list of weapon keywords (or the
    # generic markers "melee"/"ranged" when no weapon is named), e.g. a Dao's
    # "two fist attacks or two maul attacks" -> [["fist", "fist"], ["maul", "maul"]].
    # Each branch becomes its own legal Multiattack action; empty if the prose could
    # not be parsed (callers then fall back to one of each weapon).
    multiattack_options: list[list[str]] = field(default_factory=list)
    parse_ok: bool = True
    raw_text: str = ""

    def __deepcopy__(self, memo: dict) -> CompiledAction:
        # Compiled actions are static once parsed (only read during play), so all
        # deep-copied game states can safely share one instance — this skips a
        # large slice of the per-MCTS-iteration deepcopy cost.
        return self

    @property
    def is_melee(self) -> bool:
        return bool(self.attack_type) and ("mw" in self.attack_type or "ms" in self.attack_type)

    @property
    def is_ranged(self) -> bool:
        return bool(self.attack_type) and ("rw" in self.attack_type or "rs" in self.attack_type)

    @property
    def is_attack(self) -> bool:
        return self.to_hit is not None

    @property
    def is_save(self) -> bool:
        return self.save_dc is not None and not self.is_attack

    @property
    def max_range(self) -> int:
        """Furthest distance (feet) this action can reach a target."""
        if self.is_ranged:
            return self.range_long or self.range_normal or DEFAULT_RANGED_LONG
        if self.targeting == Targeting.AREA:
            return self.range_normal or self.area_size or DEFAULT_RANGED_NORMAL
        return self.reach

    def to_dict(self) -> dict:
        return {k: (v.value if isinstance(v, Enum) else v) for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, data: dict) -> CompiledAction:
        data = dict(data)
        data["cost"] = Cost(data["cost"])
        data["targeting"] = Targeting(data["targeting"])
        return cls(**data)


_AREA_RE = re.compile(r"(\d+)[- ]foot (cone|line|cube|sphere|radius|cylinder)", re.IGNORECASE)
_EMANATION_RE = re.compile(r"within (\d+) feet", re.IGNORECASE)
_USES_RE = re.compile(r"\((\d+)/(day|short rest|long rest|rest)\)", re.IGNORECASE)
_LEG_COST_RE = re.compile(r"costs?\s+(\d+)\s+actions?", re.IGNORECASE)


_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
              "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_NUM_ALT = r"one|two|three|four|five|six|seven|eight|nine|ten|\d+"
# A multiattack component: a count, an optional "melee"/"ranged" qualifier, and the
# attack noun. Handles "one with its bite", "two with its claws", "three Greatsword
# attacks", "two attacks with its scimitar", "two melee attacks", and
# "two ranged attacks with its daggers" (qualifier kept only when no weapon follows).
_MULTIATTACK_RE = re.compile(
    rf"\b({_NUM_ALT})\b"
    r"(?:\s+(melee|ranged))?"
    r"(?:\s+attacks?\s+with\s+(?:its|his|her|their)\s+"
    r"|\s+with\s+(?:its|his|her|their)\s+|\s+)([A-Za-z]+)\s*(?:attacks?)?",
    re.IGNORECASE,
)
# Routine-level alternatives ("...or two maul attacks", "Alternatively, ..."). A
# bare "or" only splits when it introduces another routine (a count / "uses" /
# "makes" / "it"); "claws or greatsword" and "longsword or its longbow" are weapon
# choices within one attack and must stay together.
_BRANCH_SPLIT_RE = re.compile(
    r"\.\s+Or\b"
    r"|\bAlternatively\b,?"
    rf"|\bor\b(?=\s+(?:{_NUM_ALT}|uses?|it|makes)\b)",
    re.IGNORECASE,
)
_MULTIATTACK_STOPWORDS = {
    "with", "its", "his", "her", "their", "and", "attack", "attacks", "of", "the",
    "spell", "spells", "cast", "casts", "use", "uses",
}


def _parse_multiattack_components(text: str) -> list[str]:
    """Best-effort parse of a single multiattack routine into an ordered list of
    singular weapon keywords, e.g. "one with its bite and two with its claws" ->
    ["bite", "claw", "claw"]. When no weapon is named, the generic "melee"/"ranged"
    qualifier is kept instead ("two melee attacks" -> ["melee", "melee"]) so callers
    can honour the attack count. Returns [] if nothing parseable is found."""
    # drop substitution clauses ("...in place of one X attack") that name a weapon
    # only to describe a swap, not an extra attack
    text = re.split(r"\b(?:in place of|instead of|instead|can replace|replaces?)\b", text)[0]
    # only the clause that enumerates the attacks ("...makes three attacks: ..." or
    # "...three melee attacks—one with its snake hair and...")
    tail = re.split(r"\battacks?\b\s*[:—]", text, maxsplit=1)
    clause = tail[1] if len(tail) > 1 else text
    components: list[str] = []
    for count_raw, kind, word in _MULTIATTACK_RE.findall(clause):
        word = word.lower()
        if word in _MULTIATTACK_STOPWORDS:
            # no weapon noun -> fall back to the generic melee/ranged marker, if any
            keyword = kind.lower() if kind else None
        else:
            keyword = word[:-1] if word.endswith("s") else word  # claws -> claw
        if not keyword:
            continue
        count = _NUM_WORDS.get(count_raw.lower())
        if count is None:
            count = int(count_raw) if count_raw.isdigit() else 0
        if count <= 0:
            continue
        components.extend([keyword] * count)
    return components


def _parse_multiattack_options(text: str) -> list[list[str]]:
    """Split multiattack prose into alternative routines ("two fist attacks or two
    maul attacks") and parse each into its own component list. Returns one list per
    branch that parsed to something; [] if none did."""
    options: list[list[str]] = []
    for branch in _BRANCH_SPLIT_RE.split(text):
        comps = _parse_multiattack_components(branch)
        if comps:
            options.append(comps)
    return options


def _clean_name(raw: str) -> str:
    name = re.sub(r"\{@.*?\}", "", raw).strip()
    name = re.sub(r"\s*\(.*?\)", "", name).strip()
    return name


def compile_action(action_json: dict, cost: Cost = Cost.ACTION) -> CompiledAction:
    raw_name = action_json.get("name", "Unknown")
    name = _clean_name(raw_name)
    entries = action_json.get("entries", [])
    text = " ".join(e for e in entries if isinstance(e, str))

    ca = CompiledAction(name=name, cost=cost, raw_text=text)

    # Multiattack is the one mechanically load-bearing field encoded as prose.
    if name.lower() == "multiattack":
        ca.is_multiattack = True
        ca.multiattack_text = text
        ca.multiattack_options = _parse_multiattack_options(text)
        ca.parse_ok = False
        return ca

    # legendary action cost, e.g. "Tail Attack (Costs 2 Actions)"
    if cost is Cost.LEGENDARY:
        m = _LEG_COST_RE.search(raw_name)
        ca.legendary_cost = int(m.group(1)) if m else 1

    # uses / recharge
    rc = re.search(r"\{@recharge\s*(\d*)\}", raw_name + " " + text)
    if rc:
        # recharge availability is tracked by recharge_ready, not a /day counter
        ca.recharge_min = int(rc.group(1)) if rc.group(1) else 6
        ca.uses_period = "recharge"
    uses = _USES_RE.search(raw_name)
    if uses:
        ca.max_uses = int(uses.group(1))
        ca.uses_period = "day"

    # attack / hit
    atk = re.search(r"\{@atk\s+([^}]+)\}", text)
    if atk:
        ca.attack_type = atk.group(1).strip()
    hit = re.search(r"\{@hit\s+([+-]?\d+)\}", text)
    if hit:
        ca.to_hit = int(hit.group(1))

    # reach / range
    reach_m = re.search(r"reach\s+(\d+)\s*ft", text)
    if reach_m:
        ca.reach = int(reach_m.group(1))
    range_m = re.search(r"range\s+(\d+)/(\d+)\s*ft", text)
    if range_m:
        ca.range_normal = int(range_m.group(1))
        ca.range_long = int(range_m.group(2))
    elif ca.attack_type and "rw" in ca.attack_type and not range_m:
        single = re.search(r"range\s+(\d+)\s*ft", text)
        if single:
            ca.range_normal = ca.range_long = int(single.group(1))
        else:
            ca.range_normal, ca.range_long = DEFAULT_RANGED_NORMAL, DEFAULT_RANGED_LONG

    # save
    dc = re.search(r"\{@dc\s+(\d+)\}", text)
    if dc:
        ca.save_dc = int(dc.group(1))
        ability = re.search(r"\{@dc\s+\d+\}\s+(\w+)", text)
        if ability:
            ca.save_ability = ability.group(1).lower()[:3]
        ca.save_half = bool(re.search(r"half as much|half the damage|half damage", text, re.IGNORECASE))

    # area
    area = _AREA_RE.search(text)
    if area:
        ca.targeting = Targeting.AREA
        ca.area_size = int(area.group(1))
        ca.area_shape = area.group(2).lower()
        if ca.range_normal is None:
            ca.range_normal = ca.area_size

    # self-centered emanation, e.g. "each creature within 10 feet of the dragon"
    # (Wing Attack and similar). Distinct from an aimed sphere: it is always
    # centered on the actor, so it only catches creatures adjacent to it.
    if ca.area_size is None:
        ema = _EMANATION_RE.search(text)
        if ema and ca.save_dc is not None and ca.to_hit is None:
            ca.targeting = Targeting.AREA
            ca.area_shape = "emanation"
            ca.area_size = int(ema.group(1))
            if ca.range_normal is None:
                ca.range_normal = ca.area_size

    # damage (first damage tag is the primary one)
    dmg = re.search(r"\{@damage\s+([^}]+)\}", text)
    if dmg:
        ca.damage_formula = dmg.group(1).strip()
        type_m = re.search(r"\{@damage[^}]+\}\)?\s+(\w+)", text)
        ca.damage_type = type_m.group(1) if type_m else None

    # rider condition
    cond = re.search(r"\{@condition\s+([^}|]+)", text)
    if cond:
        ca.condition = cond.group(1).strip().lower()
        ca.condition_save_ends = bool(
            re.search(r"save ends|end of (each of )?its turns?", text, re.IGNORECASE)
        )

    # parse_ok: a single-target attack or a save action with a known effect
    has_effect = ca.damage_formula is not None or ca.condition is not None
    resolvable = ca.is_attack or ca.is_save
    conditional = bool(re.search(r"\bif (a|an|the) creature\b", text, re.IGNORECASE))
    ca.parse_ok = resolvable and has_effect and not conditional

    return ca


@dataclass
class CompiledStatblock:
    """Everything the engine needs about a monster, derived from MM JSON."""

    name: str
    actions: list[CompiledAction] = field(default_factory=list)
    bonus_actions: list[CompiledAction] = field(default_factory=list)
    reactions: list[CompiledAction] = field(default_factory=list)
    legendary_actions: list[CompiledAction] = field(default_factory=list)
    legendary_action_budget: int = 0
    legendary_resistances: int = 0

    def __deepcopy__(self, memo: dict) -> CompiledStatblock:
        # Static after compilation (only read during play); share one instance
        # across deep-copied game states instead of recopying it every rollout.
        return self

    @property
    def all_actions(self) -> list[CompiledAction]:
        return self.actions + self.bonus_actions + self.legendary_actions

    @property
    def fully_parses(self) -> bool:
        """True if every non-multiattack action parsed cleanly. Doubles as the
        early-curriculum cohort selector."""
        return all(a.parse_ok or a.is_multiattack for a in self.all_actions)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "actions": [a.to_dict() for a in self.actions],
            "bonus_actions": [a.to_dict() for a in self.bonus_actions],
            "reactions": [a.to_dict() for a in self.reactions],
            "legendary_actions": [a.to_dict() for a in self.legendary_actions],
            "legendary_action_budget": self.legendary_action_budget,
            "legendary_resistances": self.legendary_resistances,
        }

    @classmethod
    def from_dict(cls, data: dict) -> CompiledStatblock:
        return cls(
            name=data["name"],
            actions=[CompiledAction.from_dict(a) for a in data["actions"]],
            bonus_actions=[CompiledAction.from_dict(a) for a in data["bonus_actions"]],
            reactions=[CompiledAction.from_dict(a) for a in data["reactions"]],
            legendary_actions=[CompiledAction.from_dict(a) for a in data["legendary_actions"]],
            legendary_action_budget=data["legendary_action_budget"],
            legendary_resistances=data["legendary_resistances"],
        )


def compile_statblock(monster_json: dict) -> CompiledStatblock:
    sb = CompiledStatblock(name=monster_json["name"])

    for a in monster_json.get("action", []):
        sb.actions.append(compile_action(a, Cost.ACTION))
    for a in monster_json.get("bonus", []):
        sb.bonus_actions.append(compile_action(a, Cost.BONUS))
    for a in monster_json.get("reaction", []):
        sb.reactions.append(compile_action(a, Cost.REACTION))
    for a in monster_json.get("legendary", []):
        sb.legendary_actions.append(compile_action(a, Cost.LEGENDARY))

    if sb.legendary_actions:
        la = monster_json.get("legendaryActions")
        sb.legendary_action_budget = la if isinstance(la, int) else 3

    # Legendary Resistance is a trait: "can choose to succeed (N/Day)".
    for trait in monster_json.get("trait", []):
        tname = trait.get("name", "")
        if "legendary resistance" in tname.lower():
            m = re.search(r"\((\d+)/day\)", tname, re.IGNORECASE)
            sb.legendary_resistances = int(m.group(1)) if m else 3

    return sb
