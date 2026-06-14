"""Human-playable endpoint for the 2D grid combat environment.

A tester sees *exactly* what an agent sees — the structured XML observation with
enumerated legal actions — and chooses by integer id, just like the model. The
chosen faction is human-controlled; the other side is driven by the utility
opponent. Use this to sanity-check the action space, the mask, and the realism of
encounters.

Examples:
    python play_grid_combat.py
    python play_grid_combat.py --boss "Young White Dragon" --party Knight Knight Scout
    python play_grid_combat.py --control party --tier 2 --tau 0.2 --seed 7
    python play_grid_combat.py --control both          # drive every decider yourself
"""

from __future__ import annotations

import argparse
import json
import random

from grid_env.env import CombatEnv
from grid_env.observation import render_observation
from grid_env.opponents import UtilityPolicy
from grid_env.scenario import generate_scenario

MM_PATH = "5etools-src/data/bestiary/bestiary-mm.json"


def load_monsters() -> dict:
    with open(MM_PATH) as f:
        data = json.load(f)
    return {m["name"]: m for m in data["monster"]}


def summarize(info: dict, game) -> None:
    actor = game.by_id(info["actor"]).name
    tag = " (legendary)" if info["legendary"] else ""
    print(f"\n  >> {actor}{tag}:")
    for oa in info["opportunity_attacks"]:
        print(f"      OA {game.by_id(oa['attacker']).name} -> {game.by_id(oa['target']).name}: "
              f"{'hit' if oa['landed'] else 'miss'} {oa['damage']} dmg")
    for out in info["outcomes"]:
        tgt = game.by_id(out["target"]).name
        if out["kind"] == "attack":
            res = "CRIT" if out["crit"] else ("hit" if out["landed"] else "miss")
            line = f"      {out['action']} -> {tgt}: {res}"
        else:
            line = f"      {out['action']} -> {tgt}: save {'failed' if out['landed'] else 'made'}"
            if out["used_legendary_resistance"]:
                line += " (Legendary Resistance!)"
        if out["damage"]:
            line += f", {out['damage']} dmg"
        if out["condition_applied"]:
            line += f", inflicts {out['condition_applied']}"
        if out["concentration_broken"]:
            line += ", concentration broken"
        print(line)
    if not info["outcomes"] and not info["opportunity_attacks"]:
        print("      (moved / held)")


def ask_choice(n: int) -> int | None:
    while True:
        try:
            raw = input(f"\nChoose action id [0-{n - 1}] (q to quit): ").strip()
        except EOFError:
            return None
        if raw.lower() in ("q", "quit"):
            raise SystemExit(0)
        if raw.isdigit() and 0 <= int(raw) < n:
            return int(raw)
        print("  invalid id, try again.")


def run(args: argparse.Namespace) -> None:
    monsters = load_monsters()
    rng = random.Random(args.seed)
    boss = monsters[args.boss]
    party = [monsters[name] for name in args.party]
    scenario = generate_scenario(boss, party, rng, randomize_resources=not args.no_resource_rand)

    both = args.control == "both"
    opponent = None if both else UtilityPolicy(tier=args.tier, tau=args.tau, rng=random.Random(args.seed + 1))
    agent_faction = None if both else args.control

    env = CombatEnv(scenario, agent_faction=agent_faction, opponent=opponent, rng=random.Random(args.seed + 2))
    env.reset()

    print("=" * 70)
    print(f"  GRID COMBAT — you control: {args.control}")
    print(f"  {boss['name']} (monster) vs {', '.join(p['name'] for p in party)} (party)")
    print("=" * 70)

    while not env.done:
        actor, legendary = env.current
        intents = env.legal_actions()

        human_turn = both or actor.faction == args.control
        if human_turn:
            print("\n" + render_observation(env.game, actor, intents, legendary))
            if not intents:
                print(f"\n  {actor.name} cannot act — passing.")
                choice = None
            else:
                choice = ask_choice(len(intents))
            if both:
                info = env.game.step(intents[choice] if (choice is not None and intents) else None)
                summarize(_info_dict(info), env.game)
                env._refresh()
                continue
            _, _, done, payload = env.step(choice)
            summarize(payload["step"], env.game)
            for inter in payload["intermediate"]:
                summarize(inter, env.game)
        else:
            # should not happen in single-agent mode (opponents auto-play), but
            # guard anyway
            idx = opponent.choose(env.game, actor, intents) if intents else None
            info = env.game.step(intents[idx] if idx is not None else None)
            summarize(_info_dict(info), env.game)
            env._refresh()

    print("\n" + "=" * 70)
    print(f"  COMBAT OVER — winner: {env.game.winner_faction}  (round {env.game.round_number})")
    for c in env.game.combatants:
        status = "alive" if c.is_alive else "DEAD"
        print(f"    {c.name:24s} {c.current_hp:4d}/{c.max_hp:<4d} [{status}]")
    print("=" * 70)


def _info_dict(info) -> dict:
    from dataclasses import asdict
    return asdict(info)


def main() -> None:
    p = argparse.ArgumentParser(description="Human-playable D&D grid combat (agent-identical interface)")
    p.add_argument("--boss", default="Adult Red Dragon")
    p.add_argument("--party", nargs="+", default=["Knight", "Knight", "Acolyte", "Scout"])
    p.add_argument("--control", choices=["monster", "party", "both"], default="monster")
    p.add_argument("--tier", type=int, default=2, help="opponent capability tier (0-2)")
    p.add_argument("--tau", type=float, default=0.3, help="opponent softmax temperature (0=argmax)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-resource-rand", action="store_true", help="start everyone at full resources")
    run(p.parse_args())


if __name__ == "__main__":
    main()
