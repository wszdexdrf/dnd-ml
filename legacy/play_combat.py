"""Interactive combat script: User vs Dummy (random) agent with movement."""

import json
import random

from environment.action_resolver import ActionResult
from environment.actor import Actor
from environment.combat_action import CombatAction, StepResult
from environment.combat_environment import CombatEnvironment
from environment.combat_event import ScenarioType
from environment.prompt_formatter import PromptFormat, PromptFormatter


def load_monsters(path: str = "5etools-src/data/bestiary/bestiary-mm.json") -> list:
    with open(path) as f:
        data = json.load(f)

    monsters = []
    for m in data["monster"]:
        if not m.get("action"):
            continue
        cr = m.get("cr", "0")
        if isinstance(cr, dict):
            continue
        try:
            float(cr)
        except (ValueError, TypeError):
            continue
        monsters.append(m)
    return monsters


def pick_actor(monsters: list, prompt_text: str) -> Actor:
    """Let user pick from a numbered list of monsters."""
    print(prompt_text)
    for i, m in enumerate(monsters[:20]):
        cr = m["cr"]
        hp = m["hp"].get("average", "?")
        speed_data = m.get("speed", {})
        speed = max(
            (v for v in speed_data.values() if isinstance(v, (int, float))),
            default=30,
        )
        print(f"  {i:2d}. {m['name']} (CR {cr}, HP {hp}, Speed {speed}ft)")
    print()
    while True:
        try:
            choice = int(input("Enter number: "))
            if 0 <= choice < min(20, len(monsters)):
                return Actor.from_monster_json(monsters[choice])
        except (ValueError, EOFError):
            pass
        print("Invalid choice, try again.")


def user_choose_action(valid_actions: list[CombatAction]) -> CombatAction | None:
    """Prompt the user to pick a combat action."""
    if not valid_actions:
        return None
    print("\nYour available actions:")
    for i, ca in enumerate(valid_actions):
        parts = []
        if ca.action is not None:
            if ca.action.hit_bonus != 0:
                parts.append(f"+{ca.action.hit_bonus} to hit, {ca.action.damage_formula} dmg")
            if ca.action.save_dc is not None:
                stat = ca.action.save_stat.upper() if ca.action.save_stat else "STR/DEX"
                parts.append(f"DC {ca.action.save_dc} {stat} save")
            if ca.action.save_condition:
                parts.append(f"inflicts {ca.action.save_condition}")
        if ca.is_dash:
            parts.append("Dash")
        if ca.is_disengage:
            parts.append("Disengage (safe retreat)")
        desc = ", ".join(parts) if parts else "movement only"
        print(f"  {i}. {ca.label} — {desc}")
    print()
    while True:
        try:
            choice = int(input("Choose action: "))
            if 0 <= choice < len(valid_actions):
                return valid_actions[choice]
        except (ValueError, EOFError):
            pass
        print("Invalid choice, try again.")


def dummy_choose_action(valid_actions: list[CombatAction], rng: random.Random) -> CombatAction | None:
    """Dummy agent picks a random action."""
    if not valid_actions:
        return None
    return rng.choice(valid_actions)


def main() -> None:
    monsters = load_monsters()
    if not monsters:
        print("No monsters found!")
        return

    random.shuffle(monsters)

    print("=" * 50)
    print("  D&D 5e COMBAT SIMULATOR (with Movement)")
    print("  You vs. Dummy Agent (random)")
    print("=" * 50)
    print()

    # User picks their actor
    user_actor = pick_actor(monsters, "Choose YOUR combatant:")
    print(f"\nYou chose: {user_actor.name} (HP {user_actor.hp}, AC {user_actor.ac}, Speed {user_actor.speed}ft)\n")

    # Pick a random opponent for the dummy
    dummy_actor = None
    for m in monsters:
        candidate = Actor.from_monster_json(m)
        if candidate.name != user_actor.name and candidate.actions:
            dummy_actor = candidate
            break

    if dummy_actor is None:
        print("Could not find an opponent!")
        return

    print(f"Dummy agent controls: {dummy_actor.name} (HP {dummy_actor.hp}, AC {dummy_actor.ac}, Speed {dummy_actor.speed}ft)")
    print()
    print("-" * 50)
    print("  FIGHT!")
    print("-" * 50)

    # Create environment: user is actor1 (turn 0), dummy is actor2 (turn 1)
    env = CombatEnvironment(actor1=user_actor, actor2=dummy_actor, random_seed=None)
    formatter = PromptFormatter(shuffle=False)
    dummy_rng = random.Random()

    while not env.is_over():
        state = env.get_state()
        active = state.get_active_actor()
        valid_actions = env.get_valid_combat_actions()

        # Print current state (without valid actions — those are shown separately below)
        print()
        print("-" * 10 + " COMBAT STATE " + "-" * 10)
        print(formatter.format_combat_state(
            state, env.get_state_history(), PromptFormat.NATURAL_LANGUAGE, show_valid_actions=False,
        ))
        print("-" * 10 + " END STATE " + "-" * 10)

        if active is user_actor:
            # User's turn
            if not valid_actions:
                print("You are incapacitated! Turn skipped.")
                input("(press Enter)")
                env.step(None)
            else:
                action = user_choose_action(valid_actions)
                result = env.step(action)
                _print_step_result("You", result, env.is_over())
        else:
            # Dummy's turn
            if not valid_actions:
                print(f"{dummy_actor.name} is incapacitated! Turn skipped.")
                env.step(None)
            else:
                action = dummy_choose_action(valid_actions, dummy_rng)
                print(f"{dummy_actor.name} chooses: {action.label}")
                result = env.step(action)
                _print_step_result(dummy_actor.name, result, env.is_over())

    # Final state
    state = env.get_state()
    print()
    print("=" * 50)
    print("  COMBAT OVER!")
    print("=" * 50)
    print(f"  Winner: {state.winner.name}")
    print(f"  {user_actor.name}: {user_actor.current_hp}/{user_actor.hp} HP")
    print(f"  {dummy_actor.name}: {dummy_actor.current_hp}/{dummy_actor.hp} HP")
    print(f"  Rounds: {state.round_number}")
    print(f"  Final distance: {state.distance}ft")
    print("=" * 50)


def _print_step_result(actor_label: str, result: StepResult, is_over: bool) -> None:
    """Print a concise step result including opportunity attacks."""
    # Print distance change first (movement happens before actions)
    if result.distance_before != result.distance_after:
        print(f"  Distance: {result.distance_before}ft → {result.distance_after}ft")

    # Print opportunity attack if it happened
    if result.opportunity_attack is not None:
        oa = result.opportunity_attack
        print(f"  ⚡ OPPORTUNITY ATTACK by {oa.attacker_name} ({oa.action_name}):")
        _print_action_result(oa)
        if result.action_result is None and is_over:
            print(f"  → {actor_label} was slain!")
            return

    # Print main action result
    if result.action_result is not None:
        _print_action_result(result.action_result)


def _print_action_result(ar: ActionResult) -> None:
    """Print a single ActionResult (attack, save, or escape)."""
    if ar.scenario_type == ScenarioType.ATTACK:
        hit_str = "HIT" if ar.success else "MISS"
        extras = []
        if ar.is_critical:
            extras.append("CRIT!")
        if ar.advantage:
            extras.append("with advantage")
        if ar.disadvantage:
            extras.append("with disadvantage")

        line = f"    {hit_str}"
        if ar.success and ar.damage_dealt > 0:
            line += f" for {ar.damage_dealt} damage"
        if extras:
            line += f" ({', '.join(extras)})"
        if ar.condition_applied:
            line += f" — inflicts {ar.condition_applied}!"
        print(line)

        # Secondary save triggered on hit
        if ar.secondary_save is not None:
            save = ar.secondary_save
            save_outcome = "FAILED" if save.success else "SUCCEEDED"
            save_line = f"      ↳ Save vs DC {save.target_value}: {save_outcome}"
            if save.d20_roll > 0:
                save_line += f" (d20={save.d20_roll}, total {save.total_roll})"
            if save.condition_applied:
                save_line += f" → {save.condition_applied}!"
            print(save_line)

    elif ar.scenario_type in (ScenarioType.SAVE, ScenarioType.ESCAPE):
        save_type = "Escape check" if ar.scenario_type == ScenarioType.ESCAPE else "Saving throw"
        outcome = "FAILED" if ar.success else "SUCCEEDED"
        line = f"    {save_type}: {outcome}"
        if ar.d20_roll > 0:
            line += f" (d20={ar.d20_roll}, total {ar.total_roll} vs DC {ar.target_value})"
        if ar.success and ar.damage_dealt > 0:
            line += f", {ar.damage_dealt} damage"
        if ar.condition_applied:
            line += f" — inflicts {ar.condition_applied}!"
        print(line)


if __name__ == "__main__":
    main()
