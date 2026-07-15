"""Layer 4 (opponents): a utility-based heuristic policy.

Not a learned model and not an LLM (that would burn compute reserved for the
trainee and be hard to dial). It scores each legal intent by one-ply utility over
the existing mask. Coarse difficulty is a capability tier (a superset ladder);
fine difficulty is a single softmax temperature tau over the utilities, which is
smooth and monotonic and so automatable by a difficulty controller.
"""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

from grid_env.dice import average_damage
from grid_env.resolver import creature_distance

if TYPE_CHECKING:
    from grid_env.actions import Intent
    from grid_env.combatant import Combatant
    from grid_env.game import MarkovGame

# capability tiers (superset ladder); each tier is a strict superset of the last
T0_RANDOM = 0       # uniform random legal action
T1_GREEDY = 1       # greedy expected (raw) damage, nearest target
T2_PRIORITY = 2     # + target prioritization (focus low effective-HP / casters)
T3_WEAKNESS = 3     # + exploit weaknesses: resist/vuln matchups, dump-stat saves,
                    #   don't bank on conditions the target is immune to
T4_RESOURCE = 4     # + resource economy: bank limited/recharge AoE for good moments


class UtilityPolicy:
    def __init__(self, tier: int = T2_PRIORITY, tau: float = 0.3, rng: random.Random | None = None) -> None:
        self.tier = tier
        self.tau = tau
        self.rng = rng or random.Random()

    def choose(self, game: MarkovGame, actor: Combatant, intents: list[Intent]) -> int | None:
        if not intents:
            return None
        if self.tier == T0_RANDOM:
            return self.rng.randrange(len(intents))

        utilities = [self._utility(game, actor, it) for it in intents]
        return self._sample_softmax(utilities)

    # -- scoring ------------------------------------------------------------

    def _utility(self, game: MarkovGame, actor: Combatant, intent: Intent) -> float:
        if intent.kind == "attack":
            target = game.by_id(intent.target_id)
            u = sum(self._attack_value(actor, target, comp) for comp in intent.components)
            if self.tier >= T2_PRIORITY:
                u *= self._priority(game, target)
            u -= len(intent.provokers) * 4.0  # expected self-damage from OAs
            return u
        if intent.kind == "area":
            u = 0.0
            for cid in intent.target_ids:
                tgt = game.by_id(cid)
                ev = average_damage(intent.action.damage_formula) if intent.action else 0.0
                if self.tier >= T3_WEAKNESS and intent.action:
                    ev *= tgt.damage_multiplier(intent.action.damage_type)
                # failed-save probability proxy
                p_fail = self._save_fail_prob(tgt, intent.action)
                v = ev * p_fail
                if self.tier >= T2_PRIORITY:
                    v *= self._priority(game, tgt)
                u += v
            u -= len(intent.ally_ids) * 5.0  # avoid friendly fire
            return u * self._resource_factor(intent)
        if intent.kind == "move":
            # mild positive for closing on the nearest enemy; OAs are bad
            enemies = [e for e in game.enemies_of(actor) if e.is_alive]
            if not enemies:
                return 0.0
            nearest = min(enemies, key=lambda e: creature_distance(actor, e))
            before = creature_distance(actor, nearest)
            after = _dest_distance(actor, intent.destination, nearest)
            return 0.2 * (before - after) / 5.0 - len(intent.provokers) * 4.0
        return -1.0  # passing is rarely best

    def _attack_value(self, actor: Combatant, target: Combatant, comp) -> float:
        to_hit = comp.to_hit if comp.to_hit is not None else 0
        if comp.is_attack:
            need = target.ac - to_hit
            p_hit = max(0.05, min(0.95, (21 - need) / 20.0))
        else:
            p_hit = self._save_fail_prob(target, comp)
        # T3+ reads the target's resist/immune/vuln; below that the policy swings
        # for raw damage and ignores type matchups.
        mult = target.damage_multiplier(comp.damage_type) if self.tier >= T3_WEAKNESS else 1.0
        value = p_hit * average_damage(comp.damage_formula) * mult
        if comp.condition and not self._condition_wasted(target, comp.condition):
            value += p_hit * 6.0  # control is worth a chunk of tempo
        return value

    def _condition_wasted(self, target: Combatant, condition: str) -> bool:
        """T3+ knows not to value a condition the target is immune to."""
        return self.tier >= T3_WEAKNESS and target.is_immune_to_condition(condition)

    def _save_fail_prob(self, target: Combatant, action) -> float:
        if action is None or action.save_dc is None:
            return 0.5
        if self.tier < T3_WEAKNESS:
            return 0.5  # naive: every save is a coin flip, dump stats unexploited
        ability = action.save_ability or "dex"
        need = action.save_dc - target.save_mod(ability)
        return max(0.05, min(0.95, (need - 1) / 20.0))

    def _is_limited(self, action) -> bool:
        return action is not None and (action.recharge_min is not None or action.max_uses is not None)

    def _resource_factor(self, intent: Intent) -> float:
        """T4 economy: damp spending a limited (recharge / X-per-day) area action on
        too few targets, so the boss banks its breath weapon for a worthwhile moment."""
        if self.tier < T4_RESOURCE:
            return 1.0
        if intent.kind == "area" and self._is_limited(intent.action):
            return 0.3 + 0.7 * min(1.0, len(intent.target_ids) / 2.0)
        return 1.0

    def _priority(self, game: MarkovGame, target: Combatant) -> float:
        """Focus low effective-HP and casters/healers (higher multiplier)."""
        hp_factor = 1.0 + (1.0 - target.current_hp / max(1, target.max_hp))  # 1..2
        caster = 1.4 if target.mod("wis") >= 3 or target.mod("cha") >= 3 or target.mod("int") >= 3 else 1.0
        return hp_factor * caster

    def _sample_softmax(self, utilities: list[float]) -> int:
        if self.tau <= 1e-6:
            best = max(range(len(utilities)), key=lambda i: utilities[i])
            return best
        m = max(utilities)
        weights = [math.exp((u - m) / self.tau) for u in utilities]
        total = sum(weights)
        r = self.rng.random() * total
        acc = 0.0
        for i, w in enumerate(weights):
            acc += w
            if r <= acc:
                return i
        return len(utilities) - 1


def _dest_distance(actor: Combatant, dest, enemy: Combatant) -> int:
    if dest is None:
        return creature_distance(actor, enemy)
    fp = actor.footprint
    best = 10**9
    for dx in range(fp):
        for dy in range(fp):
            for (ex, ey) in enemy.occupied_cells():
                best = min(best, max(abs(dest[0] + dx - ex), abs(dest[1] + dy - ey)))
    return best * 5
