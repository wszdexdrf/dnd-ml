"""Dice primitives. Every random draw in the engine goes through a seeded RNG
held in the game state, so episodes are fully reproducible from a serialized
scenario."""

from __future__ import annotations

import contextlib
import random
import re

_DICE_RE = re.compile(r"^(\d+)d(\d+)$")
_TERM_SPLIT_RE = re.compile(r"\s*([+-])\s*")


def roll_d20(rng: random.Random, advantage: bool = False, disadvantage: bool = False) -> int:
    """Roll a d20. Advantage and disadvantage cancel to a flat roll (5e rule:
    you never roll more than two dice regardless of how many sources apply)."""
    if advantage == disadvantage:  # both or neither
        return rng.randint(1, 20)
    a, b = rng.randint(1, 20), rng.randint(1, 20)
    return max(a, b) if advantage else min(a, b)


def _iter_terms(formula: str):
    """Yield (sign, term) for a dice formula like '2d6 + 5' or '3d10-1'."""
    parts = _TERM_SPLIT_RE.split(formula.strip())
    sign = 1
    for part in parts:
        part = part.strip()
        if part == "+":
            sign = 1
        elif part == "-":
            sign = -1
        elif part:
            yield sign, part
            sign = 1


def roll_damage(rng: random.Random, formula: str | None, critical: bool = False) -> int:
    """Roll a damage formula. On a critical hit only the dice are doubled, not
    the flat modifier (5e). Negative results clamp to 0."""
    if not formula or formula == "0":
        return 0
    total = 0
    for sign, term in _iter_terms(formula):
        m = _DICE_RE.match(term)
        if m:
            num, size = int(m.group(1)), int(m.group(2))
            rolls = num * 2 if critical else num
            total += sign * sum(rng.randint(1, size) for _ in range(rolls))
        else:
            with contextlib.suppress(ValueError):
                total += sign * int(term)
    return max(0, total)


def average_damage(formula: str | None) -> float:
    """Expected value of a damage formula. Used by the utility opponent and for
    target-priority heuristics (no RNG)."""
    if not formula or formula == "0":
        return 0.0
    total = 0.0
    for sign, term in _iter_terms(formula):
        m = _DICE_RE.match(term)
        if m:
            num, size = int(m.group(1)), int(m.group(2))
            total += sign * num * (size + 1) / 2.0
        else:
            with contextlib.suppress(ValueError):
                total += sign * float(term)
    return max(0.0, total)
