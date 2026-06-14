"""Layer 1/2: the multi-agent Markov game.

A deterministic, fully-serializable turn-based game. It owns the grid, the
combatants, initiative, the round/turn loop (with reaction reset, recharge rolls,
legendary-action windows, and condition ticking on boundaries), and a single
seeded PRNG. Crucially it is *reward-agnostic*: ``step`` returns raw quantities
(damage dealt/taken, resources spent, conditions inflicted, kills, win/loss,
round count) in an ``info`` dict, and the training loop turns those into reward.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from grid_env.actions import Intent, legal_intents
from grid_env.combatant import Combatant
from grid_env.compiler import CompiledAction
from grid_env.dice import average_damage, roll_d20
from grid_env.grid import Grid
from grid_env.resolver import Outcome, resolve_attack, resolve_save


@dataclass
class StepInfo:
    """Raw, reward-agnostic quantities produced by one decision."""

    actor: str
    faction: str
    legendary: bool = False
    damage_dealt: int = 0          # by actor to enemies
    damage_taken: int = 0          # by actor from opportunity attacks
    conditions_inflicted: int = 0
    resources_spent: int = 0       # limited uses / recharge actions / legendary actions
    kills: int = 0
    round: int = 0
    done: bool = False
    winner_faction: str | None = None
    outcomes: list[Outcome] = field(default_factory=list)
    opportunity_attacks: list[Outcome] = field(default_factory=list)


class MarkovGame:
    def __init__(self, grid: Grid, combatants: list[Combatant], rng: random.Random | None = None,
                 flanking_enabled: bool = True) -> None:
        self.grid = grid
        self.combatants = combatants
        self.rng = rng or random.Random()
        self.flanking_enabled = flanking_enabled
        self.round_number = 1
        self.turn_index = 0
        self.log: list[Outcome] = []
        self._legendary_queue: list[str] = []
        self._pending_turn_cid: str | None = None  # next main turn, begun once LA windows drain
        self._by_id = {c.cid: c for c in combatants}
        self.initiative: list[str] = self._roll_initiative()
        self._begin_turn(self._current_main_cid())

    # -- registry / queries -------------------------------------------------

    def by_id(self, cid: str) -> Combatant:
        return self._by_id[cid]

    def living_combatants(self) -> list[Combatant]:
        return [c for c in self.combatants if c.is_alive]

    def enemies_of(self, actor: Combatant) -> list[Combatant]:
        return [c for c in self.combatants if c.faction != actor.faction]

    def allies_of(self, actor: Combatant) -> list[Combatant]:
        return [c for c in self.combatants if c.faction == actor.faction]

    def factions_alive(self) -> set[str]:
        return {c.faction for c in self.combatants if c.is_alive}

    @property
    def is_over(self) -> bool:
        return len(self.factions_alive()) <= 1

    @property
    def winner_faction(self) -> str | None:
        alive = self.factions_alive()
        return next(iter(alive)) if len(alive) == 1 else None

    # -- decision pointer ---------------------------------------------------

    def current_decider(self) -> tuple[Combatant, bool]:
        """Return (combatant, is_legendary_window) whose decision is next."""
        if self._legendary_queue:
            return self.by_id(self._legendary_queue[0]), True
        return self.by_id(self._current_main_cid()), False

    def legal_intents(self) -> list[Intent]:
        actor, legendary = self.current_decider()
        return legal_intents(self, actor, legendary=legendary)

    def action_available(self, actor: Combatant, action: CompiledAction) -> bool:
        if action.max_uses is not None and actor.action_uses.get(action.name, 0) <= 0:
            return False
        return not (action.recharge_min is not None and not actor.recharge_ready.get(action.name, True))

    # -- main step ----------------------------------------------------------

    def step(self, intent: Intent | None) -> StepInfo:
        actor, legendary = self.current_decider()
        info = StepInfo(actor=actor.cid, faction=actor.faction, legendary=legendary, round=self.round_number)

        if intent is not None and intent.kind != "pass":
            self._execute(actor, intent, info)

        self._check_kills(info)
        info.done = self.is_over
        info.winner_faction = self.winner_faction

        if not info.done:
            self._advance(actor, legendary, intent)
            info.round = self.round_number
        return info

    # -- execution ----------------------------------------------------------

    def _execute(self, actor: Combatant, intent: Intent, info: StepInfo) -> None:
        # movement first (with opportunity attacks), unless legendary (no move here)
        if intent.path is not None and intent.destination is not None and intent.destination != actor.position:
            self._move(actor, intent, info)
            if not actor.is_alive:
                return

        if intent.kind == "attack":
            self._consume(actor, intent.action, intent, info)
            target = self.by_id(intent.target_id)
            for comp in intent.components:
                if not target.is_alive:
                    break
                out = resolve_attack(self.rng, self, actor, target, comp)
                self._record(out, info)
        elif intent.kind == "area":
            self._consume(actor, intent.action, intent, info)
            for cid in intent.target_ids:
                tgt = self.by_id(cid)
                if tgt.is_alive:
                    out = resolve_save(self.rng, self, actor, tgt, intent.action)
                    self._record(out, info)
            for cid in intent.ally_ids:  # friendly fire is real
                tgt = self.by_id(cid)
                if tgt.is_alive:
                    resolve_save(self.rng, self, actor, tgt, intent.action)

    def _move(self, actor: Combatant, intent: Intent, info: StepInfo) -> None:
        provokers = [] if intent.is_disengage else list(intent.provokers)
        actor.position = intent.destination
        for cid in provokers:
            enemy = self.by_id(cid)
            if not enemy.is_alive or enemy.reaction_used or not enemy.can_act():
                continue
            oa = self._best_melee_action(enemy)
            if oa is None:
                continue
            enemy.reaction_used = True
            out = resolve_attack(self.rng, self, enemy, actor, oa)
            info.opportunity_attacks.append(out)
            info.damage_taken += out.damage
            self.log.append(out)
            if not actor.is_alive:
                return

    def _consume(self, actor: Combatant, action: CompiledAction | None, intent: Intent, info: StepInfo) -> None:
        if action is None:
            return
        spent = 0
        if action.max_uses is not None:
            actor.action_uses[action.name] = actor.action_uses.get(action.name, 1) - 1
            spent += 1
        if action.recharge_min is not None:
            actor.recharge_ready[action.name] = False
            spent += 1
        if intent.is_disengage:
            spent += 1  # the action economy cost of Disengage
        info.resources_spent += spent
        # concentration bookkeeping for save/condition effects
        if action.condition and action.condition_save_ends:
            actor.concentrating_on = action.name

    def _record(self, out: Outcome, info: StepInfo) -> None:
        self.log.append(out)
        info.outcomes.append(out)
        info.damage_dealt += out.damage
        if out.condition_applied:
            info.conditions_inflicted += 1

    def _check_kills(self, info: StepInfo) -> None:
        actor = self.by_id(info.actor)
        for c in self.combatants:
            if c.faction != actor.faction and not c.is_alive and not getattr(c, "_counted_dead", False):
                c._counted_dead = True
                info.kills += 1

    # -- turn loop ----------------------------------------------------------

    def _advance(self, actor: Combatant, legendary: bool, intent: Intent | None) -> None:
        if legendary:
            # consume legendary budget; chain if the actor passed or is spent
            consumed = 0
            if intent is not None and intent.kind != "pass" and intent.action is not None:
                consumed = max(1, intent.action.legendary_cost)
            actor.legendary_actions_left -= consumed
            passed = intent is None or intent.kind == "pass"
            still_has = actor.legendary_actions_left > 0 and not passed and actor.is_alive
            if not still_has:
                self._legendary_queue.pop(0)
            self._maybe_begin_pending_turn()
            return

        # main turn ended -> tick the actor's conditions, then open legendary windows
        # for the *other* legendary creatures, using their leftover budget. The next
        # creature's turn only begins (refreshing its resources, incl. legendary
        # actions) once those windows drain -- otherwise a legendary creature that is
        # next in initiative would refresh to a full budget *before* its own pre-turn
        # window, granting it a free extra legendary action every round.
        actor.condition_tracker.tick()
        self._advance_main_pointer()
        self._legendary_queue = [
            c.cid for c in self.combatants
            if c.cid != self._pending_turn_cid and c.is_alive
            and c.statblock.legendary_actions and c.legendary_actions_left > 0
        ]
        self._maybe_begin_pending_turn()

    def _maybe_begin_pending_turn(self) -> None:
        if not self._legendary_queue and self._pending_turn_cid is not None:
            cid, self._pending_turn_cid = self._pending_turn_cid, None
            self._begin_turn(cid)

    def _advance_main_pointer(self) -> None:
        n = len(self.initiative)
        for _ in range(n):
            self.turn_index += 1
            if self.turn_index >= n:
                self.turn_index = 0
                self.round_number += 1
            cid = self.initiative[self.turn_index]
            if self.by_id(cid).is_alive:
                self._pending_turn_cid = cid
                return

    def _begin_turn(self, cid: str) -> None:
        actor = self.by_id(cid)
        actor.reaction_used = False
        actor.legendary_actions_left = actor.statblock.legendary_action_budget
        for action in actor.statblock.all_actions:
            recharging = action.recharge_min is not None and not actor.recharge_ready.get(action.name, True)
            if recharging and self.rng.randint(1, 6) >= action.recharge_min:
                actor.recharge_ready[action.name] = True

    def _current_main_cid(self) -> str:
        return self.initiative[self.turn_index]

    def _roll_initiative(self) -> list[str]:
        order = sorted(
            self.combatants,
            key=lambda c: (roll_d20(self.rng) + c.mod("dex"), c.mod("dex")),
            reverse=True,
        )
        return [c.cid for c in order]

    def _best_melee_action(self, c: Combatant) -> CompiledAction | None:
        best, best_dmg = None, -1.0
        for a in c.statblock.actions:
            if a.is_attack and a.is_melee and self.action_available(c, a):
                dmg = average_damage(a.damage_formula)
                if dmg > best_dmg:
                    best_dmg, best = dmg, a
        return best
