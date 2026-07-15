# grid_env — 2D multi-agent D&D 5e combat environment

A deterministic, fully-serializable, multi-agent Markov game with a Gym-like
interface, built from the ground up for GRPO training of a monster policy. The
rules engine is strictly **reward-agnostic**: `step` returns raw quantities in
`info` and the training loop computes the reward, so the learning regime (reward
shape, γ schedule, horizon) is tunable without touching mechanics.

This supersedes the 1D `environment/` package (advance/retreat, two actors) with
the full 2D milestone: grid + terrain, OA-aware pathfinding, line-of-sight and
cover, a central advantage resolver, conditions with real effects, legendary
actions/resistances, concentration, and many combatants across factions.

## Layered architecture

| Layer | Module | Responsibility |
|------:|--------|----------------|
| 0 | `compiler.py` | 5etools JSON → typed `CompiledAction` (cost, recharge, area, save, `parse_ok` whitelist) |
| 1 | `grid.py` | 5-ft grid, terrain flags, Chebyshev distance, LoS, corner-traced cover |
| 1 | `combatant.py` | position/footprint, HP/temp-HP, resources, conditions, faction, full serialization |
| 1/2 | `game.py` | initiative, turn/round loop, legendary windows, reward-agnostic `StepInfo` |
| 2 | `pathfinding.py` | OA- and difficult-terrain-aware Dijkstra/A* with reachable sets |
| 2 | `resolver.py` | one `resolve_roll` collecting all adv/disadv; damage/resist; legendary resistance; concentration |
| 3 | `actions.py` | factored `(action, target, implied-movement)` bundles + pure-movement intents = the legal-action mask |
| 3 | `observation.py` | structured XML observation (statblock, combatants, terrain, enumerated legal actions) |
| 3 | `env.py` | `CombatEnv.reset/step` (manual or single-agent-with-opponent modes) |
| 4 | `opponents.py` | utility heuristic policy, capability tiers T0–T4 + softmax-τ knob |
| 4 | `scenario.py` | scenario = serialized state; generator with terrain/resource randomization |

### Opponent difficulty: two orthogonal knobs

Difficulty is a **capability tier** (a strict superset ladder of what the policy
reasons about) crossed with a **softmax temperature τ** over the resulting
utilities (lower τ = sharper exploitation; the *hard* extreme is τ→0 / argmax).

| Tier | Adds | Regime |
|-----:|------|--------|
| T0 | random legal action | scoring |
| T1 | greedy expected *raw* damage, nearest target | scoring |
| T2 | target prioritization (focus low eff-HP / casters) | scoring |
| T3 | exploit weaknesses: resist/vuln matchups, dump-stat saves, skip immune conditions | scoring |
| T4 | resource economy: bank limited/recharge AoE for high-value moments | scoring |
| T5+ | *planned*: tempo/control discipline, positioning, team coordination (blackboard), 2–3 ply expectimax, MCTS | blackboard / search |

Lower tiers are deliberately naive — type matchups and save odds only switch on
at T3 — so each rung is observably stronger than the last.

## Run the tests

```bash
python -m pytest tests/ -q          # 61 component + integration tests
```

Unit tests use synthetic statblocks (exercising the real tag parser); a few
integration tests load the Monster Manual JSON and skip if it is absent.

## Play it as an agent would

The human endpoint presents the **exact** XML observation the model sees and
takes an integer action id:

```bash
python play_grid_combat.py                                   # you drive the dragon
python play_grid_combat.py --control party --tier 2 --tau 0.2
python play_grid_combat.py --control both                    # drive every decider
python play_grid_combat.py --boss "Young White Dragon" --party Knight Knight Scout
```

## Training loop sketch (reward computed outside the engine)

```python
env = CombatEnv(scenario, agent_faction="monster", opponent=UtilityPolicy(tier=2, tau=0.3))
obs = env.reset()
while not env.done:
    action_id = policy(obs)                 # the LLM picks a legal intent id
    obs, _, done, info = env.step(action_id)
    # reward = efficient_damage(info) + gamma * terminal_win_bonus(info)
```

`info["step"]` carries `damage_dealt`, `damage_taken`, `resources_spent`,
`conditions_inflicted`, `kills`, `round`, and `winner_faction` — enough to build
the efficient-damage reward and a γ-annealed terminal bonus without changing
mechanics. Hold the scenario fixed within a GRPO group; randomize between groups.
