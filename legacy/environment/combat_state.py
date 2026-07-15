from __future__ import annotations

from dataclasses import dataclass, field

from environment.action import Action
from environment.action_resolver import ActionResult
from environment.actor import Actor
from environment.combat_action import MOVEMENT_INCREMENT, CombatAction

DEFAULT_STARTING_DISTANCE = 30
MAX_DISTANCE = 300


@dataclass
class StateSnapshot:
    """A snapshot of combat state at a point in time (before an action is taken)."""

    round_number: int
    active_actor_name: str
    target_actor_name: str
    actor1_hp: int
    actor1_max_hp: int
    actor1_conditions: list[str]
    actor2_hp: int
    actor2_max_hp: int
    actor2_conditions: list[str]
    distance: int = DEFAULT_STARTING_DISTANCE
    action_taken: ActionResult | None = None  # Filled after action resolves
    opportunity_attack: ActionResult | None = None  # OA triggered during this turn
    turn_label: str = ""  # Label of the CombatAction chosen (for display)
    movement: int = 0  # Distance moved this turn (positive=advance, negative=retreat)


@dataclass
class CombatState:
    """Manages turn-based combat state between two actors."""

    participants: tuple[Actor, Actor]
    distance: int = DEFAULT_STARTING_DISTANCE
    current_turn: int = 0  # Index into participants (0 or 1)
    round_number: int = 1
    history: list[ActionResult] = field(default_factory=list)
    is_over: bool = False
    winner: Actor | None = None

    def get_active_actor(self) -> Actor:
        """Get the actor whose turn it currently is."""
        return self.participants[self.current_turn]

    def get_target_actor(self) -> Actor:
        """Get the opponent of the active actor."""
        return self.participants[1 - self.current_turn]

    def get_valid_combat_actions(self) -> list[CombatAction]:
        """Generate all valid (movement + action) combinations for the active actor."""
        active = self.get_active_actor()
        target = self.get_target_actor()

        # Incapacitated: no actions at all
        if active.condition_tracker.prevents_actions():
            return []

        effective_speed = active.get_effective_speed()
        is_prone = active.has_condition("prone")

        # Standing from prone costs half movement
        stand_cost = effective_speed // 2 if is_prone else 0
        movement_budget = effective_speed - stand_cost

        # If prone and crawling (not standing), movement costs double
        # We handle this by offering "stand + move + action" vs "crawl + action"
        # For simplicity: if prone, we always stand first (half speed used),
        # then move with remaining budget.

        actions: list[CombatAction] = []

        # Charmed restriction
        cannot_attack_target = active.condition_tracker.cannot_attack(target)

        # Collect valid attack actions
        valid_attack_actions = self._get_valid_attack_actions(active, target, cannot_attack_target)

        # Get the enemy's best melee reach (for determining if retreat triggers OA)
        enemy_reach = self._get_max_melee_reach(target)
        in_enemy_reach = self.distance <= enemy_reach

        # --- Generate action combinations ---

        # 1. Melee actions: advance to reach + attack
        for action in valid_attack_actions:
            if not action.is_melee:
                continue
            distance_to_reach = max(0, self.distance - action.reach)
            if distance_to_reach <= movement_budget:
                movement = distance_to_reach
                label = f"{action.name}" if movement == 0 else f"Advance {movement}ft and {action.name}"
                actions.append(CombatAction(
                    action=action,
                    movement=movement,
                    stand_from_prone=is_prone,
                    label=label,
                ))

        # 2. Ranged actions: from current position (no movement needed)
        for action in valid_attack_actions:
            if not action.is_ranged:
                continue
            # Must be within long range
            max_range = action.range_long or action.range_normal or MAX_DISTANCE
            if self.distance <= max_range:
                label = f"{action.name}"
                actions.append(CombatAction(
                    action=action,
                    movement=0,
                    stand_from_prone=is_prone,
                    label=label,
                ))

        # 3. Retreat + ranged actions (move away, then shoot)
        if movement_budget > 0:
            for action in valid_attack_actions:
                if not action.is_ranged:
                    continue
                retreat_distance = min(movement_budget, MAX_DISTANCE - self.distance)
                retreat_distance = (retreat_distance // MOVEMENT_INCREMENT) * MOVEMENT_INCREMENT
                if retreat_distance <= 0:
                    continue
                new_distance = self.distance + retreat_distance
                max_range = action.range_long or action.range_normal or MAX_DISTANCE
                if new_distance > max_range:
                    continue
                label = f"Retreat {retreat_distance}ft and {action.name}"
                actions.append(CombatAction(
                    action=action,
                    movement=-retreat_distance,
                    stand_from_prone=is_prone,
                    label=label,
                ))

        # 4. Pure movement: advance
        if movement_budget > 0:
            advance = min(movement_budget, self.distance)
            advance = (advance // MOVEMENT_INCREMENT) * MOVEMENT_INCREMENT
            if advance > 0:
                actions.append(CombatAction(
                    action=None,
                    movement=advance,
                    stand_from_prone=is_prone,
                    label=f"Advance {advance}ft",
                ))

        # 5. Pure movement: retreat
        if movement_budget > 0:
            retreat = min(movement_budget, MAX_DISTANCE - self.distance)
            retreat = (retreat // MOVEMENT_INCREMENT) * MOVEMENT_INCREMENT
            if retreat > 0:
                actions.append(CombatAction(
                    action=None,
                    movement=-retreat,
                    stand_from_prone=is_prone,
                    label=f"Retreat {retreat}ft",
                ))

        # 6. Dash: advance (uses action, doubles movement)
        dash_budget = effective_speed * 2 - stand_cost
        if dash_budget > 0:
            dash_advance = min(dash_budget, self.distance)
            dash_advance = (dash_advance // MOVEMENT_INCREMENT) * MOVEMENT_INCREMENT
            if dash_advance > 0:
                actions.append(CombatAction(
                    action=None,
                    movement=dash_advance,
                    is_dash=True,
                    stand_from_prone=is_prone,
                    label=f"Dash — advance {dash_advance}ft",
                ))

        # 7. Dash: retreat (uses action, doubles movement)
        if dash_budget > 0:
            dash_retreat = min(dash_budget, MAX_DISTANCE - self.distance)
            dash_retreat = (dash_retreat // MOVEMENT_INCREMENT) * MOVEMENT_INCREMENT
            if dash_retreat > 0:
                actions.append(CombatAction(
                    action=None,
                    movement=-dash_retreat,
                    is_dash=True,
                    stand_from_prone=is_prone,
                    label=f"Dash — retreat {dash_retreat}ft",
                ))

        # 8. Disengage + retreat (uses action, no opportunity attack)
        if in_enemy_reach and movement_budget > 0:
            retreat = min(movement_budget, MAX_DISTANCE - self.distance)
            retreat = (retreat // MOVEMENT_INCREMENT) * MOVEMENT_INCREMENT
            if retreat > 0:
                actions.append(CombatAction(
                    action=None,
                    movement=-retreat,
                    is_disengage=True,
                    stand_from_prone=is_prone,
                    label=f"Disengage and retreat {retreat}ft",
                ))

        # If grappled/restrained (speed=0), filter to only in-place actions
        if effective_speed == 0:
            actions = [a for a in actions if a.movement == 0]

        return actions

    def advance_turn(self) -> None:
        """Advance to the next actor's turn. Tick conditions on the ending actor."""
        # Tick conditions on the actor whose turn just ended
        active = self.get_active_actor()
        active.condition_tracker.tick()

        # Switch turns
        self.current_turn = 1 - self.current_turn

        # Increment round when we wrap back to actor 0
        if self.current_turn == 0:
            self.round_number += 1

    def check_combat_over(self) -> None:
        """Check if combat has ended (any participant at 0 HP)."""
        for i, actor in enumerate(self.participants):
            if actor.current_hp <= 0:
                self.is_over = True
                # Winner is the other participant
                self.winner = self.participants[1 - i]
                return

    def snapshot(self) -> StateSnapshot:
        """Capture the current state as an immutable snapshot."""
        a1, a2 = self.participants
        return StateSnapshot(
            round_number=self.round_number,
            active_actor_name=self.get_active_actor().name,
            target_actor_name=self.get_target_actor().name,
            actor1_hp=a1.current_hp,
            actor1_max_hp=a1.hp,
            actor1_conditions=[c.name for c in a1.condition_tracker.active_conditions],
            actor2_hp=a2.current_hp,
            actor2_max_hp=a2.hp,
            actor2_conditions=[c.name for c in a2.condition_tracker.active_conditions],
            distance=self.distance,
        )

    def _get_valid_attack_actions(
        self, active: Actor, target: Actor, cannot_attack_target: bool
    ) -> list[Action]:
        """Filter actor's actions to those that are mechanically usable."""
        valid: list[Action] = []
        for action in active.actions:
            if action.name.lower() == "multiattack":
                continue
            if action.hit_bonus == 0 and action.save_dc is None:
                continue
            if cannot_attack_target and action.hit_bonus != 0:
                continue
            valid.append(action)
        return valid

    @staticmethod
    def _get_max_melee_reach(actor: Actor) -> int:
        """Get the longest melee reach among an actor's actions."""
        max_reach = 0
        for action in actor.actions:
            if action.is_melee and action.name.lower() != "multiattack":
                max_reach = max(max_reach, action.reach)
        return max_reach if max_reach > 0 else 5
