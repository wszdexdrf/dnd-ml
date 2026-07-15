from __future__ import annotations

import random

from environment.action import Action
from environment.action_resolver import ActionResult, resolve_action
from environment.actor import Actor
from environment.combat_action import CombatAction, StepResult
from environment.combat_event import CombatEvent, ScenarioType
from environment.combat_state import DEFAULT_STARTING_DISTANCE, MAX_DISTANCE, CombatState, StateSnapshot


class CombatEnvironment:
    """D&D 5e combat environment with movement, distance, and opportunity attacks.

    Stateful mode:
        env = CombatEnvironment(actor1=goblin, actor2=dragon, random_seed=42)
        actions = env.get_valid_combat_actions()
        result = env.step(actions[0])

    Stateless mode (backward compatible event generation):
        env = CombatEnvironment(monsters_list=[...], random_seed=42)
        event = env.generate_event()
    """

    def __init__(
        self,
        monsters_list: list | None = None,
        random_seed: int | None = None,
        actor1: Actor | None = None,
        actor2: Actor | None = None,
        starting_distance: int = DEFAULT_STARTING_DISTANCE,
    ) -> None:
        self._rng = random.Random(random_seed)

        # Stateless mode
        self.monsters = monsters_list

        # Stateful mode
        self._state: CombatState | None = None
        self._state_history: list[StateSnapshot] = []
        if actor1 is not None and actor2 is not None:
            actor1.reset_for_combat()
            actor2.reset_for_combat()
            self._state = CombatState(
                participants=(actor1, actor2),
                distance=starting_distance,
            )

    # ------------------------------------------------------------------
    # Stateful API
    # ------------------------------------------------------------------

    def get_state(self) -> CombatState:
        """Return the current combat state."""
        if self._state is None:
            raise RuntimeError("Stateful API requires actor1 and actor2 in constructor")
        return self._state

    def get_valid_combat_actions(self) -> list[CombatAction]:
        """Get valid combat actions for the currently active actor."""
        return self.get_state().get_valid_combat_actions()

    def get_state_history(self) -> list[StateSnapshot]:
        """Return the full history of state snapshots."""
        return self._state_history

    def step(self, combat_action: CombatAction | None) -> StepResult:
        """Execute a combat action (movement + action) and advance the turn.

        Turn flow:
        1. Record pre-action snapshot
        2. Handle standing from prone (movement cost already factored into action generation)
        3. Process movement (update distance)
        4. Check opportunity attack if retreating from enemy reach
        5. If opportunity attack kills actor → combat over, return early
        6. Resolve main action at the new distance
        7. Check combat over
        8. Advance turn

        Pass combat_action=None to skip the turn (incapacitated).
        """
        state = self.get_state()

        if state.is_over:
            raise RuntimeError("Combat is already over")

        attacker = state.get_active_actor()
        target = state.get_target_actor()

        # Snapshot state before action
        snapshot = state.snapshot()
        distance_before = state.distance

        # --- Skip turn (incapacitated) ---
        if combat_action is None:
            self._state_history.append(snapshot)
            state.advance_turn()
            return StepResult(
                action_result=None,
                opportunity_attack=None,
                distance_before=distance_before,
                distance_after=state.distance,
            )

        # --- Handle standing from prone ---
        if combat_action.stand_from_prone and attacker.has_condition("prone"):
            attacker.remove_condition("prone")

        # --- Process movement ---
        opportunity_attack_result: ActionResult | None = None

        if combat_action.movement != 0:
            # Determine if retreat triggers opportunity attack
            enemy_reach = state._get_max_melee_reach(target)
            was_in_reach = state.distance <= enemy_reach

            # Apply movement: positive = toward (reduce distance), negative = away (increase)
            if combat_action.movement > 0:
                # Advancing
                state.distance = max(0, state.distance - combat_action.movement)
            else:
                # Retreating
                state.distance = min(MAX_DISTANCE, state.distance + abs(combat_action.movement))

            # Check opportunity attack: retreating out of reach without Disengage
            will_be_out_of_reach = state.distance > enemy_reach
            triggers_oa = (
                combat_action.is_retreat
                and was_in_reach
                and will_be_out_of_reach
                and not combat_action.is_disengage
                and not target.condition_tracker.prevents_actions()
            )

            if triggers_oa:
                oa_action = target.get_best_melee_action()
                if oa_action is not None:
                    # Opportunity attack resolves at the original distance (within reach)
                    opportunity_attack_result = resolve_action(
                        self._rng, target, attacker, oa_action,
                        ScenarioType.ATTACK, distance=enemy_reach,
                    )
                    state.history.append(opportunity_attack_result)

                    # Check if the opportunity attack killed the active actor
                    if attacker.current_hp <= 0:
                        state.check_combat_over()
                        snapshot.action_taken = None
                        snapshot.opportunity_attack = opportunity_attack_result
                        snapshot.turn_label = combat_action.label
                        snapshot.movement = combat_action.movement
                        self._state_history.append(snapshot)
                        return StepResult(
                            action_result=None,
                            opportunity_attack=opportunity_attack_result,
                            distance_before=distance_before,
                            distance_after=state.distance,
                        )

        # --- Resolve main action ---
        action_result: ActionResult | None = None

        if combat_action.action is not None:
            scenario_type = self._resolve_scenario_type(combat_action.action)
            action_result = resolve_action(
                self._rng, attacker, target, combat_action.action,
                scenario_type, distance=state.distance,
            )
            state.history.append(action_result)

        # Attach result and movement info to snapshot
        snapshot.action_taken = action_result
        snapshot.opportunity_attack = opportunity_attack_result
        snapshot.turn_label = combat_action.label
        snapshot.movement = combat_action.movement
        self._state_history.append(snapshot)

        # Check if combat ended
        state.check_combat_over()

        # Advance turn (if combat is still going)
        if not state.is_over:
            state.advance_turn()

        return StepResult(
            action_result=action_result,
            opportunity_attack=opportunity_attack_result,
            distance_before=distance_before,
            distance_after=state.distance,
        )

    def reset(self, starting_distance: int | None = None) -> CombatState:
        """Reset both actors and start a new combat."""
        state = self.get_state()
        for actor in state.participants:
            actor.reset_for_combat()
        distance = starting_distance if starting_distance is not None else DEFAULT_STARTING_DISTANCE
        self._state = CombatState(participants=state.participants, distance=distance)
        self._state_history = []
        return self._state

    def is_over(self) -> bool:
        """Check if the combat has ended."""
        return self.get_state().is_over

    # ------------------------------------------------------------------
    # Stateless API (backward compatible)
    # ------------------------------------------------------------------

    def generate_event(self) -> CombatEvent:
        """Select a random attacker, target, and action, then resolve the scenario into a CombatEvent."""
        attacker, action = self._select_attacker_and_action()
        target = self._rng.choice(self.monsters)

        target_modifiers = {
            stat: target.get_stat_modifier(stat)
            for stat in ("str", "dex", "con", "int", "wis", "cha")
        }

        scenario_type = self._resolve_scenario_type(action)
        save_stat, target_modifier = self._resolve_modifier(
            scenario_type, action, target_modifiers
        )

        ground_truth = self._compute_ground_truth(
            scenario_type, target.ac, action.hit_bonus, action.save_dc, target_modifier
        )

        return CombatEvent(
            attacker_name=attacker.name,
            target_name=target.name,
            action_name=action.name,
            scenario_type=scenario_type,
            target_ac=target.ac,
            target_modifiers=target_modifiers,
            hit_bonus=action.hit_bonus,
            save_dc=action.save_dc,
            save_stat=save_stat,
            target_modifier=target_modifier,
            ground_truth=ground_truth,
        )

    def generate_event_batch(self, num_samples: int = 4) -> list[CombatEvent]:
        return [self.generate_event() for _ in range(num_samples)]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _select_attacker_and_action(self) -> tuple:
        while True:
            attacker = self._rng.choice(self.monsters)
            if not attacker.actions:
                continue

            valid_actions = [
                a
                for a in attacker.actions
                if a.name.lower() != "multiattack"
                and (a.hit_bonus != 0 or a.save_dc is not None)
            ]
            if not valid_actions:
                continue

            action = self._rng.choice(valid_actions)
            return attacker, action

    def _resolve_scenario_type(self, action: Action) -> ScenarioType:
        attack_available = action.hit_bonus != 0
        save_available = action.save_dc is not None and action.save_stat is not None
        escape_available = action.save_dc is not None

        candidates: list[ScenarioType] = []
        if attack_available:
            candidates.append(ScenarioType.ATTACK)
        if save_available:
            candidates.append(ScenarioType.SAVE)
        if escape_available:
            candidates.append(ScenarioType.ESCAPE)

        if not candidates:
            return ScenarioType.ESCAPE

        return self._rng.choice(candidates)

    @staticmethod
    def _resolve_modifier(
        scenario_type: ScenarioType,
        action: Action,
        target_modifiers: dict[str, int],
    ) -> tuple[str | None, int]:
        """Return (resolved_stat, relevant_modifier) for the scenario."""
        if scenario_type == ScenarioType.ATTACK:
            return None, 0

        if scenario_type == ScenarioType.SAVE:
            stat = action.save_stat
            return stat, target_modifiers[stat]

        # Escape: pick the better of STR/DEX
        str_mod = target_modifiers["str"]
        dex_mod = target_modifiers["dex"]
        if str_mod >= dex_mod:
            return "str", str_mod
        return "dex", dex_mod

    @staticmethod
    def _compute_ground_truth(
        scenario_type: ScenarioType,
        target_ac: int,
        hit_bonus: int,
        save_dc: int | None,
        target_modifier: int,
    ) -> str:
        raw = target_ac - hit_bonus if scenario_type == ScenarioType.ATTACK else save_dc - target_modifier
        return str(max(2, min(20, raw)))
