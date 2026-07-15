"""Layer 4 (scenarios): a scenario *is* a serialized state.

Full serialization powers exploring starts and reproducibility. The generator
randomizes more than positions — terrain, party size/composition, and resource
state (start partly spent) — because "win with least resources" is degenerate if
everyone always starts full. Grids are sized comfortably larger than a standard
30-ft (6-square) move so positioning actually has room to matter.

GRPO invariant: all G completions in a group must share the same scenario and
decision state. Randomize *between* groups, hold fixed *within*. Serialize once,
replay G times.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from grid_env.combatant import Combatant
from grid_env.game import MarkovGame
from grid_env.grid import Cell, Grid, Terrain

MIN_GRID = 20  # >= move radius headroom: 30ft = 6 squares each way


@dataclass
class Scenario:
    grid: Grid
    combatants: list[Combatant]
    flanking_enabled: bool = True
    seed: int | None = None
    meta: dict = field(default_factory=dict)

    def __deepcopy__(self, memo: dict) -> Scenario:
        # A scenario is an immutable template (only read in reset/make_game), so a
        # deep-copied env can share it instead of cloning the grid + combatant
        # templates on every MCTS rollout.
        return self

    def make_game(self, rng: random.Random | None = None) -> MarkovGame:
        # combatants are cloned via serialization so the scenario can seed many games
        clones = [Combatant.from_dict(c.to_dict()) for c in self.combatants]
        r = rng if rng is not None else random.Random(self.seed)
        return MarkovGame(self.grid.copy(), clones, rng=r, flanking_enabled=self.flanking_enabled)

    def to_dict(self) -> dict:
        return {
            "grid": self.grid.to_dict(),
            "combatants": [c.to_dict() for c in self.combatants],
            "flanking_enabled": self.flanking_enabled,
            "seed": self.seed,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Scenario:
        return cls(
            grid=Grid.from_dict(data["grid"]),
            combatants=[Combatant.from_dict(c) for c in data["combatants"]],
            flanking_enabled=data.get("flanking_enabled", True),
            seed=data.get("seed"),
            meta=data.get("meta", {}),
        )


def scatter_terrain(grid: Grid, rng: random.Random, n_features: int = 8) -> None:
    """Sprinkle walls / obstacles / difficult terrain for cover and chokepoints."""
    choices = [Terrain.WALL, Terrain.OBSTACLE, Terrain.DIFFICULT, Terrain.HAZARD]
    weights = [0.25, 0.30, 0.35, 0.10]
    for _ in range(n_features):
        x = rng.randint(2, grid.width - 3)
        y = rng.randint(2, grid.height - 3)
        terrain = rng.choices(choices, weights)[0]
        grid.set_terrain((x, y), terrain)
        if terrain in (Terrain.DIFFICULT, Terrain.HAZARD) and rng.random() < 0.5:
            grid.set_terrain((x + 1, y), terrain)


def _randomize_resources(c: Combatant, rng: random.Random) -> None:
    """Start a fraction of a fight in: partly spent HP / limited uses / legendary
    resistances, so resource efficiency is a live objective from turn 1."""
    if rng.random() < 0.5:
        c.current_hp = max(1, int(c.max_hp * rng.uniform(0.4, 1.0)))
    for name in list(c.action_uses):
        if c.action_uses[name] > 0 and rng.random() < 0.4:
            c.action_uses[name] = rng.randint(0, c.action_uses[name])
    if c.legendary_resist_left and rng.random() < 0.4:
        c.legendary_resist_left = rng.randint(0, c.legendary_resist_left)


def generate_scenario(
    boss_json: dict,
    party_jsons: list[dict],
    rng: random.Random,
    width: int = 24,
    height: int = 24,
    randomize_resources: bool = True,
    n_terrain: int = 8,
) -> Scenario:
    """Build a boss-vs-party encounter with numeric asymmetry (1 boss vs many),
    random terrain, and randomized starting resources. Validity-filtered so the
    boss can reach someone and nobody starts dead."""
    width = max(width, MIN_GRID)
    height = max(height, MIN_GRID)
    grid = Grid(width, height)
    scatter_terrain(grid, rng, n_terrain)

    combatants: list[Combatant] = []
    occupied: set[Cell] = set()

    def place(json, cid, faction, region) -> Combatant:
        c = Combatant.from_monster_json(json, cid=cid, faction=faction)
        pos = _free_cell(grid, occupied, rng, region, c.footprint)
        c.position = pos
        occupied.update(c.occupied_cells())
        return c

    boss = place(boss_json, "boss", "monster", region=(width // 2 - 2, 2, width // 2 + 2, 6))
    combatants.append(boss)
    for i, pj in enumerate(party_jsons):
        combatants.append(place(pj, f"pc{i}", "party", region=(2, height - 7, width - 3, height - 3)))

    if randomize_resources:
        for c in combatants:
            _randomize_resources(c, rng)

    return Scenario(grid=grid, combatants=combatants, seed=rng.randint(0, 2**31),
                    meta={"boss": boss.name, "party_size": len(party_jsons)})


def _free_cell(grid: Grid, occupied: set[Cell], rng: random.Random, region, footprint: int) -> Cell:
    x0, y0, x1, y1 = region
    for _ in range(500):
        x = rng.randint(max(0, x0), min(grid.width - footprint, x1))
        y = rng.randint(max(0, y0), min(grid.height - footprint, y1))
        cells = [(x + dx, y + dy) for dx in range(footprint) for dy in range(footprint)]
        if all(grid.passable(c) and c not in occupied for c in cells):
            return (x, y)
    # fallback: scan the whole grid
    for x in range(grid.width - footprint + 1):
        for y in range(grid.height - footprint + 1):
            cells = [(x + dx, y + dy) for dx in range(footprint) for dy in range(footprint)]
            if all(grid.passable(c) and c not in occupied for c in cells):
                return (x, y)
    raise ValueError("no free cell for placement")
