import json
import random
from enum import Enum

from environment.combat_action import CombatAction
from environment.combat_event import CombatEvent, ScenarioType
from environment.combat_state import CombatState, StateSnapshot
from environment.conditions import CONDITION_EFFECTS

STAT_NAMES = ("str", "dex", "con", "int", "wis", "cha")


class PromptFormat(Enum):
    XML = "xml"
    NATURAL_LANGUAGE = "natural_language"
    JSON = "json"


class ReasoningStyle(Enum):
    VERBOSE = "verbose"
    CONCISE = "concise"


class PromptFormatter:
    """Converts a CombatEvent into a prompt string in various formats.

    Supports positional shuffling, attribute masking, and reasoning variation.
    """

    def __init__(self, shuffle: bool = False, show_condition_effects: bool = True) -> None:
        self.shuffle = shuffle
        self.show_condition_effects = show_condition_effects

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def format(
        self,
        event: CombatEvent,
        format_type: PromptFormat = PromptFormat.XML,
        mask_probability: float = 0.0,
    ) -> str:
        formatters = {
            PromptFormat.XML: self.format_xml,
            PromptFormat.NATURAL_LANGUAGE: self.format_natural_language,
            PromptFormat.JSON: self.format_json,
        }
        return formatters[format_type](event, mask_probability)

    def format_xml(self, event: CombatEvent, mask_probability: float = 0.0) -> str:
        masked = self._compute_mask(mask_probability)

        header_fields: list[str] = [
            f"Attacker: {event.attacker_name}",
            f"Action: {event.action_name}",
            f"Target: {event.target_name}",
        ]
        if not masked["target_ac"]:
            header_fields.append(f"Target AC: {event.target_ac}")

        stat_order = self._shuffled_stats()
        mod_fields = [
            f"Target {s.upper()} Mod: {event.target_modifiers[s]:+d}"
            for s in stat_order
            if not masked[f"mod_{s}"]
        ]

        all_fields = header_fields + mod_fields
        if self.shuffle:
            random.shuffle(all_fields)

        prompt = "<combat_state>\n" + "\n".join(all_fields) + "\n</combat_state>"
        prompt += self._mechanic_line_xml(event, masked)
        prompt += "\n<task>Calculate the minimum d20 roll needed to succeed. Output logic in <Thought> and the exact integer in <Final_Answer>.</task>"
        return prompt

    def format_natural_language(self, event: CombatEvent, mask_probability: float = 0.0) -> str:
        masked = self._compute_mask(mask_probability)

        stat_order = self._shuffled_stats()
        visible_mods = [
            f"{s.upper()} {event.target_modifiers[s]:+d}"
            for s in stat_order
            if not masked[f"mod_{s}"]
        ]

        info_sentences: list[str] = [
            f"A {event.attacker_name} is using {event.action_name} against a {event.target_name}.",
        ]

        ac_part = f"AC {event.target_ac}" if not masked["target_ac"] else ""
        mod_part = f"ability modifiers: {', '.join(visible_mods)}" if visible_mods else ""
        if ac_part and mod_part:
            info_sentences.append(f"The target has {ac_part} and {mod_part}.")
        elif ac_part:
            info_sentences.append(f"The target has {ac_part}.")
        elif mod_part:
            info_sentences.append(f"The target has {mod_part}.")

        info_sentences.append(self._mechanic_line_natural(event, masked))

        if self.shuffle:
            random.shuffle(info_sentences)

        info_sentences.append(
            "What is the minimum d20 roll needed to succeed? "
            "Show your reasoning step by step, then give the final integer answer."
        )
        return "\n".join(info_sentences)

    def format_json(self, event: CombatEvent, mask_probability: float = 0.0) -> str:
        masked = self._compute_mask(mask_probability)

        stat_order = self._shuffled_stats()
        visible_mods = {
            s: event.target_modifiers[s]
            for s in stat_order
            if not masked[f"mod_{s}"]
        }

        combat_state_items: list[tuple[str, object]] = [
            ("attacker", event.attacker_name),
            ("action", event.action_name),
            ("target", event.target_name),
        ]
        if not masked["target_ac"]:
            combat_state_items.append(("target_ac", event.target_ac))
        if visible_mods:
            combat_state_items.append(("target_modifiers", visible_mods))

        if self.shuffle:
            random.shuffle(combat_state_items)

        payload: dict[str, object] = {
            "combat_state": dict(combat_state_items),
            "mechanic": self._mechanic_dict(event, masked),
            "task": "Calculate the minimum d20 roll needed to succeed. Provide step-by-step reasoning and the final integer answer.",
        }
        return json.dumps(payload, indent=2)

    def generate_reasoning_chain(
        self,
        event: CombatEvent,
        style: ReasoningStyle | None = None,
    ) -> tuple[str, str]:
        """Generate a reasoning chain and final answer in the given style."""
        if style is None:
            style = random.choice(list(ReasoningStyle))

        generators = {
            ReasoningStyle.VERBOSE: self._reasoning_verbose,
            ReasoningStyle.CONCISE: self._reasoning_concise,
        }
        return generators[style](event)

    # ------------------------------------------------------------------
    # Masking logic
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_mask(mask_probability: float) -> dict[str, bool]:
        """Decide which fields to mask for this prompt."""
        mask: dict[str, bool] = {
            "target_ac": random.random() < mask_probability,
            "hit_bonus": random.random() < mask_probability,
            "save_dc": random.random() < mask_probability,
        }
        for s in STAT_NAMES:
            mask[f"mod_{s}"] = random.random() < mask_probability
        return mask

    # ------------------------------------------------------------------
    # Reasoning styles
    # ------------------------------------------------------------------

    def _reasoning_verbose(self, event: CombatEvent) -> tuple[str, str]:
        """Full step-by-step reasoning with narrative explanation."""
        thought = "<Thought>"
        thought += "\nFirst I need to identify the mechanic being used."

        if event.scenario_type == ScenarioType.ATTACK:
            thought += "\nThe mechanic is an Attack Roll."
            thought += "\nFor an Attack Roll, the formula is: Required Roll = Target AC - Hit Bonus."
            thought += f"\nTarget AC is {event.target_ac} and Hit Bonus is {event.hit_bonus}."
            raw = event.target_ac - event.hit_bonus
            thought += f"\nCalculating: Required Roll = {event.target_ac} - {event.hit_bonus} = {raw}."
            thought += self._clamping_note(raw)
            final_answer = str(max(2, min(20, raw)))

        elif event.scenario_type == ScenarioType.SAVE:
            stat_upper = event.save_stat.upper() if event.save_stat else "?"
            thought += f"\nThe mechanic is a Saving Throw using {stat_upper}."
            thought += f"\nFor a Saving Throw, the formula is: Required Roll = DC - Target's {stat_upper} Modifier."
            thought += f"\nDC is {event.save_dc} and Target's {stat_upper} Modifier is {event.target_modifier}."
            raw = event.save_dc - event.target_modifier
            thought += f"\nCalculating: Required Roll = {event.save_dc} - {event.target_modifier} = {raw}."
            thought += self._clamping_note(raw)
            final_answer = str(max(2, min(20, raw)))

        else:
            stat_upper = event.save_stat.upper() if event.save_stat else "?"
            thought += "\nThe mechanic is an Escape Check."
            thought += "\nThe target can choose STR or DEX. We assume optimal choice (higher modifier)."
            thought += (
                f"\nTarget STR Mod is {event.target_modifiers['str']} "
                f"and Target DEX Mod is {event.target_modifiers['dex']}."
            )
            thought += f"\nThe target will choose {stat_upper} with a modifier of {event.target_modifier}."
            raw = event.save_dc - event.target_modifier
            thought += f"\nCalculating: Required Roll = {event.save_dc} - {event.target_modifier} = {raw}."
            thought += self._clamping_note(raw)
            final_answer = str(max(2, min(20, raw)))

        thought += "\n</Thought>"
        return thought, final_answer

    def _reasoning_concise(self, event: CombatEvent) -> tuple[str, str]:
        """Terse reasoning: just the formula and numbers."""
        raw, final_answer = self._compute_raw_and_answer(event)

        if event.scenario_type == ScenarioType.ATTACK:
            thought = f"<Thought>\n{event.target_ac} - {event.hit_bonus} = {raw}"
        elif event.scenario_type == ScenarioType.SAVE:
            stat_upper = event.save_stat.upper() if event.save_stat else "?"
            thought = f"<Thought>\nDC {event.save_dc} - {stat_upper} mod {event.target_modifier} = {raw}"
        else:
            stat_upper = event.save_stat.upper() if event.save_stat else "?"
            thought = f"<Thought>\nDC {event.save_dc} - best({event.target_modifiers['str']}, {event.target_modifiers['dex']}) = {event.save_dc} - {event.target_modifier} = {raw}"

        if raw != int(final_answer):
            thought += f", clamped to {final_answer}"
        thought += "\n</Thought>"
        return thought, final_answer

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_raw_and_answer(self, event: CombatEvent) -> tuple[int, str]:
        if event.scenario_type == ScenarioType.ATTACK:
            raw = event.target_ac - event.hit_bonus
        else:
            raw = event.save_dc - event.target_modifier
        return raw, str(max(2, min(20, raw)))

    def _shuffled_stats(self) -> list[str]:
        stats = list(STAT_NAMES)
        if self.shuffle:
            random.shuffle(stats)
        return stats

    @staticmethod
    def _clamping_note(raw: int) -> str:
        if raw < 2:
            return "\nSince a natural 1 always fails, the minimum required roll is 2."
        if raw > 20:
            return "\nSince a natural 20 always succeeds, the maximum required roll is 20."
        return ""

    @staticmethod
    def _mechanic_line_xml(event: CombatEvent, masked: dict[str, bool]) -> str:
        if event.scenario_type == ScenarioType.ATTACK:
            if masked["hit_bonus"]:
                return "\nMechanic: Attacker rolls to hit."
            return f"\nMechanic: Attacker rolls to hit with a +{event.hit_bonus} bonus."
        if event.scenario_type == ScenarioType.SAVE:
            if masked["save_dc"]:
                return f"\nMechanic: Target must make a {event.save_stat.upper()} saving throw."
            return f"\nMechanic: Target must make a {event.save_stat.upper()} saving throw against DC {event.save_dc}."
        if masked["save_dc"]:
            return "\nMechanic: Target must make an escape check. Target can choose STR or DEX. Assume optimal choice."
        return f"\nMechanic: Target must make an escape check against DC {event.save_dc}. Target can choose STR or DEX. Assume optimal choice."

    @staticmethod
    def _mechanic_line_natural(event: CombatEvent, masked: dict[str, bool]) -> str:
        if event.scenario_type == ScenarioType.ATTACK:
            if masked["hit_bonus"]:
                return "The attacker rolls to hit against the target's AC."
            return f"The attacker rolls to hit with a +{event.hit_bonus} bonus against the target's AC."
        if event.scenario_type == ScenarioType.SAVE:
            if masked["save_dc"]:
                return f"The target must make a {event.save_stat.upper()} saving throw."
            return f"The target must make a {event.save_stat.upper()} saving throw against DC {event.save_dc}."
        if masked["save_dc"]:
            return "The target must escape using either STR or DEX — assume optimal choice."
        return f"The target must escape (DC {event.save_dc}) using either STR or DEX — assume optimal choice."

    @staticmethod
    def _mechanic_dict(event: CombatEvent, masked: dict[str, bool]) -> dict[str, object]:
        if event.scenario_type == ScenarioType.ATTACK:
            d: dict[str, object] = {"type": "attack_roll"}
            if not masked["hit_bonus"]:
                d["hit_bonus"] = event.hit_bonus
            return d
        if event.scenario_type == ScenarioType.SAVE:
            d = {"type": "saving_throw", "save_stat": event.save_stat}
            if not masked["save_dc"]:
                d["dc"] = event.save_dc
            return d
        d = {"type": "escape_check", "options": ["str", "dex"]}
        if not masked["save_dc"]:
            d["dc"] = event.save_dc
        return d

    # ------------------------------------------------------------------
    # Stateful combat formatting
    # ------------------------------------------------------------------

    def format_combat_state(
        self,
        state: CombatState,
        history: list[StateSnapshot],
        format_type: PromptFormat = PromptFormat.XML,
        show_valid_actions: bool = True,
    ) -> str:
        """Serialize combat history, current state, and valid actions."""
        formatters = {
            PromptFormat.XML: self._format_combat_xml,
            PromptFormat.NATURAL_LANGUAGE: self._format_combat_natural,
            PromptFormat.JSON: self._format_combat_json,
        }
        return formatters[format_type](state, history, show_valid_actions)

    def _format_combat_xml(self, state: CombatState, history: list[StateSnapshot], show_valid_actions: bool = True) -> str:
        lines = []

        lines.append("<combat>")
        lines.append(f"<distance>{state.distance}ft</distance>")
        lines.append("<participants>")
        for actor in state.participants:
            cond_str = self._format_conditions_xml(actor, self.show_condition_effects)
            lines.append(
                f"  <actor name=\"{actor.name}\" hp=\"{actor.current_hp}/{actor.hp}\" "
                f"ac=\"{actor.ac}\" speed=\"{actor.speed}ft\" conditions=\"{cond_str}\"/>"
            )
        lines.append("</participants>")

        # History
        if history:
            lines.append("<history>")
            for snap in history:
                lines.append(self._format_snapshot_xml(snap))
            lines.append("</history>")

        # Current turn
        active = state.get_active_actor()
        target = state.get_target_actor()
        lines.append(
            f"<current_turn round=\"{state.round_number}\" actor=\"{active.name}\" "
            f"target=\"{target.name}\" distance=\"{state.distance}ft\"/>"
        )

        # Valid combat actions
        if show_valid_actions:
            valid_actions = state.get_valid_combat_actions()
            lines.append(f"<valid_actions actor=\"{active.name}\">")
            if not valid_actions:
                lines.append("  <none reason=\"incapacitated\"/>")
            else:
                for i, ca in enumerate(valid_actions):
                    parts = [f"id=\"{i}\"", f"label=\"{ca.label}\""]
                    if ca.action is not None:
                        parts.append(f"action=\"{ca.action.name}\"")
                        if ca.action.hit_bonus != 0:
                            parts.append(f"hit_bonus=\"+{ca.action.hit_bonus}\"")
                            parts.append(f"damage=\"{ca.action.damage_formula}\"")
                        if ca.action.save_dc is not None:
                            stat_str = ca.action.save_stat.upper() if ca.action.save_stat else "STR/DEX"
                            parts.append(f"save_dc=\"{ca.action.save_dc}\"")
                            parts.append(f"save_stat=\"{stat_str}\"")
                    if ca.movement != 0:
                        parts.append(f"movement=\"{ca.movement:+d}ft\"")
                    if ca.is_dash:
                        parts.append("dash=\"true\"")
                    if ca.is_disengage:
                        parts.append("disengage=\"true\"")
                    lines.append(f"  <option {' '.join(parts)}/>")
            lines.append("</valid_actions>")

        lines.append("</combat>")
        return "\n".join(lines)

    def _format_combat_natural(self, state: CombatState, history: list[StateSnapshot], show_valid_actions: bool = True) -> str:
        a1, a2 = state.participants
        parts = []

        parts.append(
            f"Combat between {a1.name} ({a1.current_hp}/{a1.hp} HP, AC {a1.ac}, speed {a1.speed}ft) "
            f"and {a2.name} ({a2.current_hp}/{a2.hp} HP, AC {a2.ac}, speed {a2.speed}ft)."
        )
        parts.append(f"Distance: {state.distance}ft apart.")

        for actor in state.participants:
            parts.append(self._format_conditions_natural(actor, self.show_condition_effects))

        # History
        if history:
            parts.append("")
            parts.append("Combat log:")
            for snap in history:
                parts.append(self._format_snapshot_natural(snap))

        # Current turn
        active = state.get_active_actor()
        parts.append("")
        parts.append(f"Round {state.round_number} — {active.name}'s turn.")

        # Valid combat actions
        if show_valid_actions:
            valid_actions = state.get_valid_combat_actions()
            if not valid_actions:
                parts.append(f"{active.name} cannot act (incapacitated).")
            else:
                parts.append(f"{active.name}'s available actions:")
                for i, ca in enumerate(valid_actions):
                    desc = self._describe_combat_action(ca)
                    parts.append(f"  {i}. {ca.label} — {desc}")

        return "\n".join(parts)

    def _format_combat_json(self, state: CombatState, history: list[StateSnapshot], show_valid_actions: bool = True) -> str:
        active = state.get_active_actor()

        payload: dict[str, object] = {
            "combat": {
                "distance": state.distance,
                "participants": [
                    self._actor_to_dict(actor) for actor in state.participants
                ],
                "history": [
                    self._snapshot_to_dict(snap) for snap in history
                ],
                "current_turn": {
                    "round": state.round_number,
                    "active_actor": active.name,
                    "target_actor": state.get_target_actor().name,
                },
                "is_over": state.is_over,
            }
        }
        if show_valid_actions:
            payload["combat"]["valid_actions"] = {
                "actor": active.name,
                "actions": [
                    self._combat_action_to_dict(i, ca)
                    for i, ca in enumerate(state.get_valid_combat_actions())
                ],
            }
        if state.winner:
            payload["combat"]["winner"] = state.winner.name

        return json.dumps(payload, indent=2)

    # ------------------------------------------------------------------
    # Stateful formatting helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_snapshot_xml(snap: StateSnapshot) -> str:
        result = snap.action_taken
        if result is None:
            if snap.turn_label:
                line = (f"  <turn round=\"{snap.round_number}\" actor=\"{snap.active_actor_name}\" "
                        f"distance=\"{snap.distance}ft\">"
                        f"{snap.turn_label}</turn>")
            else:
                line = (f"  <turn round=\"{snap.round_number}\" actor=\"{snap.active_actor_name}\" "
                        f"distance=\"{snap.distance}ft\">"
                        f"Skipped (incapacitated)</turn>")
            parts = [line]
        else:
            parts = [f"  <turn round=\"{snap.round_number}\" actor=\"{snap.active_actor_name}\" "
                     f"distance=\"{snap.distance}ft\">"]

            if result.scenario_type == ScenarioType.ATTACK:
                hit_str = "hit" if result.success else "miss"
                parts.append(f"    {result.attacker_name} attacked {result.target_name} with {result.action_name}: {hit_str}")
                parts.append(f"    (roll: {result.d20_roll} + {result.total_roll - result.d20_roll} = {result.total_roll} vs AC {result.target_value})")

                # Secondary save triggered on hit
                if result.secondary_save is not None:
                    save = result.secondary_save
                    save_outcome = "failed" if save.success else "succeeded"
                    parts.append(f"    <secondary_save dc=\"{save.target_value}\" outcome=\"{save_outcome}\"")
                    if save.d20_roll > 0:
                        parts.append(f"      roll=\"{save.d20_roll}\" total=\"{save.total_roll}\"")
                    if save.condition_applied:
                        parts.append(f"      condition=\"{save.condition_applied}\"")
                    parts.append("    />")
            else:
                save_str = "failed" if result.success else "succeeded"
                save_type = "escape check" if result.scenario_type == ScenarioType.ESCAPE else "saving throw"
                parts.append(f"    {result.attacker_name} used {result.action_name} on {result.target_name}: {save_type} {save_str}")
                if result.d20_roll > 0:
                    parts.append(f"    (save roll: {result.d20_roll} + {result.total_roll - result.d20_roll} = {result.total_roll} vs DC {result.target_value})")
                else:
                    parts.append(f"    (auto-{save_str}: immune or condition)")

            if result.success:
                details = []
                if result.is_critical:
                    details.append("critical")
                if result.advantage:
                    details.append("advantage")
                if result.disadvantage:
                    details.append("disadvantage")
                if result.damage_dealt > 0:
                    details.append(f"{result.damage_dealt} damage")
                if result.condition_applied:
                    details.append(f"applied {result.condition_applied}")
                if details:
                    parts.append(f"    [{', '.join(details)}]")
            parts.append("  </turn>")

        # Opportunity attack
        if snap.opportunity_attack is not None:
            oa = snap.opportunity_attack
            oa_hit = "hit" if oa.success else "miss"
            oa_parts = [f"  <opportunity_attack attacker=\"{oa.attacker_name}\" action=\"{oa.action_name}\" result=\"{oa_hit}\""]
            if oa.success and oa.damage_dealt > 0:
                oa_parts.append(f"    damage=\"{oa.damage_dealt}\"")
            oa_parts.append("  />")
            parts.extend(oa_parts)

        return "\n".join(parts)

    @staticmethod
    def _format_snapshot_natural(snap: StateSnapshot) -> str:
        lines: list[str] = []
        result = snap.action_taken

        if result is None:
            if snap.turn_label:
                lines.append(f"  Round {snap.round_number}: {snap.active_actor_name} — {snap.turn_label} (dist: {snap.distance}ft)")
            else:
                lines.append(f"  Round {snap.round_number}: {snap.active_actor_name} is incapacitated, turn skipped. (dist: {snap.distance}ft)")
        elif result.scenario_type == ScenarioType.ATTACK:
            hit_str = "hits" if result.success else "misses"
            line = f"  Round {snap.round_number}: {result.attacker_name} attacks with {result.action_name} → {hit_str}"
            line += f" (d20={result.d20_roll}, total {result.total_roll} vs AC {result.target_value})"

            if result.success:
                extras = []
                if result.is_critical:
                    extras.append("CRIT")
                if result.advantage:
                    extras.append("ADV")
                if result.disadvantage:
                    extras.append("DISADV")
                if result.damage_dealt > 0:
                    extras.append(f"{result.damage_dealt} dmg")
                if result.condition_applied:
                    extras.append(f"applies {result.condition_applied}")
                if extras:
                    line += f" [{', '.join(extras)}]"

            # Secondary save (e.g. DC 14 STR save on hit)
            if result.secondary_save is not None:
                save = result.secondary_save
                if save.success:
                    save_line = f"    ↳ {result.target_name} fails DC {save.target_value} {save.action_name} save"
                else:
                    save_line = f"    ↳ {result.target_name} makes DC {save.target_value} {save.action_name} save"
                if save.d20_roll > 0:
                    save_line += f" (d20={save.d20_roll}, total {save.total_roll})"
                if save.condition_applied:
                    save_line += f" → {save.condition_applied}!"
                lines.append(line)
                lines.append(save_line)
            else:
                lines.append(line)
        else:
            save_str = "fails save" if result.success else "makes save"
            line = f"  Round {snap.round_number}: {result.attacker_name} uses {result.action_name} → {result.target_name} {save_str}"
            if result.d20_roll > 0:
                line += f" (d20={result.d20_roll}, total {result.total_roll} vs DC {result.target_value})"
            else:
                line += f" (auto-fail/immune vs DC {result.target_value})"

            if result.success:
                extras = []
                if result.damage_dealt > 0:
                    extras.append(f"{result.damage_dealt} dmg")
                if result.condition_applied:
                    extras.append(f"applies {result.condition_applied}")
                if extras:
                    line += f" [{', '.join(extras)}]"
            lines.append(line)

        # Opportunity attack (shown as indented sub-line after the turn)
        if snap.opportunity_attack is not None:
            oa = snap.opportunity_attack
            oa_hit_str = "hits" if oa.success else "misses"
            oa_line = f"    ↳ OA: {oa.attacker_name} attacks with {oa.action_name} → {oa_hit_str}"
            if oa.success and oa.damage_dealt > 0:
                oa_line += f" [{oa.damage_dealt} dmg]"
            lines.append(oa_line)

        return "\n".join(lines)

    @staticmethod
    def _snapshot_to_dict(snap: StateSnapshot) -> dict:
        result = snap.action_taken
        d: dict = {
            "round": snap.round_number,
            "actor": snap.active_actor_name,
            "distance": snap.distance,
        }
        if result is None:
            d["action"] = snap.turn_label or None
            d["outcome"] = "movement" if snap.turn_label else "skipped"
            if snap.movement != 0:
                d["movement"] = snap.movement
        else:
            d["action"] = result.action_name
            d["target"] = result.target_name
            d["type"] = result.scenario_type.value
            if result.scenario_type == ScenarioType.ATTACK:
                d["outcome"] = "hit" if result.success else "miss"
            else:
                d["outcome"] = "save_failed" if result.success else "save_succeeded"
            d["d20_roll"] = result.d20_roll
            d["total"] = result.total_roll
            d["vs"] = result.target_value
            d["damage"] = result.damage_dealt
            if result.is_critical:
                d["critical"] = True
            if result.advantage:
                d["advantage"] = True
            if result.disadvantage:
                d["disadvantage"] = True
            if result.condition_applied:
                d["condition_applied"] = result.condition_applied
            # Secondary save on hit
            if result.secondary_save is not None:
                save = result.secondary_save
                d["secondary_save"] = {
                    "dc": save.target_value,
                    "outcome": "save_failed" if save.success else "save_succeeded",
                    "d20_roll": save.d20_roll,
                    "total": save.total_roll,
                    "condition_applied": save.condition_applied,
                }

        # Opportunity attack
        if snap.opportunity_attack is not None:
            oa = snap.opportunity_attack
            d["opportunity_attack"] = {
                "attacker": oa.attacker_name,
                "action": oa.action_name,
                "outcome": "hit" if oa.success else "miss",
                "damage": oa.damage_dealt,
            }
        return d

    def _actor_to_dict(self, actor) -> dict:
        conditions = self._conditions_to_list(actor)
        return {
            "name": actor.name,
            "hp": actor.current_hp,
            "max_hp": actor.hp,
            "ac": actor.ac,
            "speed": actor.speed,
            "conditions": conditions,
        }

    @staticmethod
    def _combat_action_to_dict(index: int, ca: CombatAction) -> dict:
        d: dict = {"id": index, "label": ca.label}
        if ca.action is not None:
            d["action"] = ca.action.name
            if ca.action.hit_bonus != 0:
                d["hit_bonus"] = ca.action.hit_bonus
                d["damage"] = ca.action.damage_formula
            if ca.action.save_dc is not None:
                d["save_dc"] = ca.action.save_dc
                d["save_stat"] = ca.action.save_stat.upper() if ca.action.save_stat else "STR/DEX"
            if ca.action.save_condition:
                d["condition"] = ca.action.save_condition
        if ca.movement != 0:
            d["movement"] = ca.movement
        if ca.is_dash:
            d["dash"] = True
        if ca.is_disengage:
            d["disengage"] = True
        return d

    @staticmethod
    def _describe_combat_action(ca: CombatAction) -> str:
        """Short description of a combat action for natural language output.

        Movement info is already in the label, so only describe the action type.
        """
        parts: list[str] = []
        if ca.is_dash:
            parts.append("Dash")
        elif ca.is_disengage:
            parts.append("Disengage (safe retreat)")
        elif ca.action is not None:
            if ca.action.hit_bonus != 0:
                parts.append(f"+{ca.action.hit_bonus} to hit, {ca.action.damage_formula} dmg")
            if ca.action.save_dc is not None:
                stat = ca.action.save_stat.upper() if ca.action.save_stat else "STR/DEX"
                parts.append(f"DC {ca.action.save_dc} {stat} save")
            if ca.action.save_condition:
                parts.append(f"inflicts {ca.action.save_condition}")
        return ", ".join(parts) if parts else "movement only"

    @staticmethod
    def _format_conditions_natural(actor, show_effects: bool) -> str:
        """Format an actor's conditions for natural language output."""
        conds = actor.condition_tracker.active_conditions
        if not conds:
            return f"  {actor.name} conditions: none"
        if not show_effects:
            return f"  {actor.name} conditions: {', '.join(c.name for c in conds)}"
        parts = []
        for c in conds:
            effect = CONDITION_EFFECTS.get(c.name)
            if effect:
                parts.append(f"{c.name} ({effect.describe()})")
            else:
                parts.append(c.name)
        return f"  {actor.name} conditions: {', '.join(parts)}"

    @staticmethod
    def _format_conditions_xml(actor, show_effects: bool) -> str:
        """Format an actor's conditions as an XML attribute or element."""
        conds = actor.condition_tracker.active_conditions
        if not conds:
            return "none"
        if not show_effects:
            return ", ".join(c.name for c in conds)
        parts = []
        for c in conds:
            effect = CONDITION_EFFECTS.get(c.name)
            if effect:
                parts.append(f"{c.name} ({effect.describe()})")
            else:
                parts.append(c.name)
        return ", ".join(parts)

    def _conditions_to_list(self, actor) -> list:
        """Format conditions for JSON output."""
        conds = actor.condition_tracker.active_conditions
        if not self.show_condition_effects:
            return [c.name for c in conds]
        result = []
        for c in conds:
            entry: dict = {"name": c.name}
            effect = CONDITION_EFFECTS.get(c.name)
            if effect:
                entry["effects"] = effect.describe()
            result.append(entry)
        return result
