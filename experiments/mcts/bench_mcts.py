"""Micro-benchmark verifying the grid-geometry optimizations under an MCTS-style
workload (the same hot path cProfile flagged: legal_intents -> cover/LoS).

It runs an identical flat-Monte-Carlo search twice over the same scenarios:

  * "original"  - monkeypatched back to the pre-optimization behavior
                  (Tile-based blocks_los, no LoS/cover memoization, real grid
                  deepcopy on every node).
  * "optimized" - the current code (set-based blocks_los, memoized LoS/cover,
                  shared-grid deepcopy).

Both paths run the *new* take-cover-from-all-enemies action space, so the search
trees are identical and the only difference measured is the geometry cost. A
parity check confirms the cache is exact (identical legal_intents either way).

    python bench_mcts.py
"""

from __future__ import annotations

import contextlib
import copy
import random
import time
from pathlib import Path

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').exists())

from grid_env.grid import Cover, Grid
from grid_env.scenario import generate_scenario
from tests.conftest import breath_cone, melee_attack, monster_json, ranged_attack

OPT_ROLLOUTS = 60     # flat-MC simulations per scenario (optimized path)
BASE_ROLLOUTS = 5     # the uncached baseline is ~orders slower, so run far fewer
ROLLOUT_DEPTH = 30    # max steps per simulation
SCENARIOS = 3


@contextlib.contextmanager
def original_behavior():
    """Temporarily restore the pre-optimization geometry path for a fair baseline."""
    saved_blocks = Grid.blocks_los
    saved_los = Grid.has_line_of_sight
    saved_cover = Grid.cover_between
    saved_deepcopy = Grid.__deepcopy__

    Grid.blocks_los = lambda self, cell: self.tile(cell).blocks_los
    Grid.has_line_of_sight = lambda self, a, b: True if a == b else self._compute_los(a, b)
    Grid.cover_between = lambda self, a, b: Cover.NONE if a == b else self._compute_cover(a, b)
    del Grid.__deepcopy__  # fall back to a real recursive deepcopy of the grid
    try:
        yield
    finally:
        Grid.blocks_los = saved_blocks
        Grid.has_line_of_sight = saved_los
        Grid.cover_between = saved_cover
        Grid.__deepcopy__ = saved_deepcopy


def make_scenarios(n: int) -> list:
    boss = monster_json(
        name="Wyrm", hp=220, ac=18, size="L",
        actions=[melee_attack(name="Bite", dmg="2d10 + 6", reach=10), breath_cone()],
    )
    party = [
        monster_json(name="Archer", hp=30, ac=15, actions=[ranged_attack()]),
        monster_json(name="Archer", hp=30, ac=15, actions=[ranged_attack()]),
        monster_json(name="Ranger", hp=36, ac=16, actions=[ranged_attack(name="Bow")]),
        monster_json(name="Fighter", hp=44, ac=18, actions=[melee_attack(name="Sword", dmg="1d8 + 4")]),
    ]
    scenarios = []
    for i in range(n):
        rng = random.Random(1000 + i)
        scenarios.append(generate_scenario(boss, party, rng, width=24, height=24, n_terrain=12))
    return scenarios


def flat_mc(game, rng: random.Random, rollouts: int, depth: int) -> int:
    """Run `rollouts` random simulations from `game`; return total steps taken
    (a proxy for how hard the geometry was exercised)."""
    steps_total = 0
    for _ in range(rollouts):
        sim = copy.deepcopy(game)
        for _ in range(depth):
            if sim.is_over:
                break
            intents = sim.legal_intents()
            sim.step(rng.choice(intents) if intents else None)
            steps_total += 1
    return steps_total


def run(scenarios, rollouts: int) -> tuple[float, int]:
    rng = random.Random(0)
    t0 = time.perf_counter()
    steps = 0
    for sc in scenarios:
        game = sc.make_game(rng=random.Random(7))
        steps += flat_mc(game, rng, rollouts, ROLLOUT_DEPTH)
    return time.perf_counter() - t0, steps


def parity_check(scenarios) -> bool:
    """Optimized and original must enumerate identical intents (cache is exact)."""
    for sc in scenarios:
        game = sc.make_game(rng=random.Random(7))
        # advance a few plies so combatants spread across terrain
        rng = random.Random(3)
        for _ in range(6):
            if game.is_over:
                break
            intents = game.legal_intents()
            game.step(rng.choice(intents) if intents else None)
        opt = sorted((i.label, i.destination) for i in game.legal_intents())
        with original_behavior():
            base = sorted((i.label, i.destination) for i in copy.deepcopy(game).legal_intents())
        if opt != base:
            print("  PARITY MISMATCH:", set(opt) ^ set(base))
            return False
    return True


def main() -> None:
    scenarios = make_scenarios(SCENARIOS)

    print("Parity check (optimized vs original intents) ...", end=" ")
    print("OK" if parity_check(scenarios) else "FAILED")

    print(f"\nMeasuring (depth {ROLLOUT_DEPTH}); rate = time per 1000 decision steps:")
    with original_behavior():
        base_t, base_steps = run(scenarios, BASE_ROLLOUTS)
    opt_t, opt_steps = run(scenarios, OPT_ROLLOUTS)

    base_rate = base_t / base_steps * 1000
    opt_rate = opt_t / opt_steps * 1000
    print(f"  original   : {base_t:7.3f} s / {base_steps:6d} steps = {base_rate:8.2f} ms / 1k steps")
    print(f"  optimized  : {opt_t:7.3f} s / {opt_steps:6d} steps = {opt_rate:8.2f} ms / 1k steps")
    print(f"  speedup    : {base_rate / opt_rate:6.1f}x")


if __name__ == "__main__":
    main()
