# dnd-rl — D&D 5e combat as a multi-agent learning environment

![Status: WIP](https://img.shields.io/badge/status-WIP-orange)
[![Live demo](https://img.shields.io/badge/demo-play%20online-brightgreen)](https://website-9hu.pages.dev/demo/dnd-combat)

> **▶ [Try the playable demo](https://website-9hu.pages.dev/demo/dnd-combat)** — a small static front-end for the combat environment, hosted on Cloudflare Pages.

A research codebase for teaching machines to fight well in **Dungeons & Dragons 5e**
tactical combat. It pairs two things:

1. **A combat simulator** — a deterministic, fully-serializable, multi-agent
   Markov game built directly from [5etools](https://5e.tools) monster data, with
   a Gym-like interface and a strictly *reward-agnostic* rules engine.
2. **A suite of agents** evaluated on it — heuristic opponents, an **MCTS**
   planner, and **LLM** policies (zero-shot eval) that pick actions from the same
   structured observation a human tester sees. Separate **SFT/LoRA fine-tuning
   experiments** probe the base model's declarative D&D knowledge and prompt
   formats — exploratory groundwork for GRPO policy training, not trained policies
   themselves.

The canonical Python engine lives in [`dnd_combat_py/grid_env/`](dnd_combat_py/grid_env/),
with a performance-oriented **Rust port** in [`dnd_combat_rs/`](dnd_combat_rs/) for
large-scale training rollouts.

---

## Why this exists

D&D combat is a clean testbed for tactical decision-making: discrete turns,
a rich but bounded action space (attacks, spells, saves, conditions, movement,
opportunity attacks, legendary actions), partial information via line-of-sight
and cover, and strong type/resistance matchups. The design goal is to train a
**monster policy** — an agent controlling a boss against a party — and to compare
learning regimes (search vs. RL) on identical mechanics.

The rules engine never computes reward. `step()` returns raw quantities
(`damage_dealt`, `damage_taken`, `resources_spent`, `conditions_inflicted`,
`kills`, `round`, `winner_faction`) in `info`, and the *training loop* decides how
to score them. That keeps reward shape, γ schedule, and horizon tunable without
touching mechanics.

---

## Repository map

| Path | What it is | Status |
|------|------------|--------|
| [`dnd_combat_py/grid_env/`](dnd_combat_py/grid_env/) | **2D grid combat environment** — terrain, LoS/cover, OA-aware pathfinding, conditions, legendary actions, factored action space, XML observations. The canonical engine. | **Current** |
| [`dnd_combat_py/tests/`](dnd_combat_py/tests/) | pytest suite for `grid_env` (component + integration). | **Current** |
| [`dnd_combat_rs/`](dnd_combat_rs/) | **Rust port** of `grid_env` for fast batched rollouts, with PyO3 bindings (`import dnd_combat`) and a `training` feature (rayon). | **Current** |
| `play_grid_combat.py` | Human-playable endpoint for `grid_env` (you see the exact agent observation). | Current |
| [`experiments/mcts/`](experiments/mcts/) | MCTS planner over `grid_env` — `mcts_agent.ipynb` (300-game eval with Wilson CIs), `bench_mcts.py`, `profile_mcts.py`. | Current |
| [`experiments/mcts_rust/`](experiments/mcts_rust/) | MCTS on the Rust `dnd_combat` env (`mcts_agent_rust.ipynb`) — in progress. | In progress |
| [`experiments/llm_baseline/`](experiments/llm_baseline/) | LLM-on-Rust baseline: `baseline_qwen_rust.ipynb` — Qwen2.5-0.5B-Instruct vs the Rust env, 50 LLM vs 50 random episodes, shuffled action IDs, full combat history. The setup GRPO training builds on. | Current |
| [`experiments/grpo_groundwork/`](experiments/grpo_groundwork/) | Exploratory SFT/LoRA experiments (`baseline_transformers`, `baseline_ollama`, `sft_transformers`, `sft_transformers_lora`, `generator_solver`) probing declarative D&D knowledge and prompt formats. Groundwork for GRPO — **not** trained combat policies. | Exploratory |
| [`legacy/environment/`](legacy/environment/) | **Legacy 1D environment** (advance/retreat, two actors) plus a rich LLM `prompt_formatter`. Kept importable for the grpo_groundwork notebooks; new work should target `grid_env`. | **Legacy** |
| [`legacy/play_combat.py`](legacy/play_combat.py) | Human-playable endpoint for the legacy 1D environment. | Legacy |
| [`archive/`](archive/) | Frozen notebooks (EDA dumps, legacy sanity checks, superseded baselines). Not actively maintained. | Archive |
| `5etools-src/` | Third-party 5etools data/source (bestiary JSON). **Git-ignored** — see [Data](#data-5etools). | External |

---

## Architecture (grid_env)

The engine is layered so each tier depends only on the ones below it. Full detail
lives in [`dnd_combat_py/grid_env/README.md`](dnd_combat_py/grid_env/README.md); the summary:

| Layer | Module | Responsibility |
|------:|--------|----------------|
| 0 | `compiler.py` | 5etools JSON → typed `CompiledAction` (cost, recharge, area, save, `parse_ok` whitelist) |
| 1 | `grid.py` | 5-ft grid, terrain flags, Chebyshev distance, line-of-sight, corner-traced cover |
| 1 | `combatant.py` | position/footprint, HP/temp-HP, resources, conditions, faction, full serialization |
| 1 | `conditions.py` | D&D 5e condition mechanics (`ConditionTracker`, `CONDITION_EFFECTS`) |
| 1/2 | `game.py` | initiative, turn/round loop, legendary windows, reward-agnostic `StepInfo` |
| 2 | `pathfinding.py` | OA- and difficult-terrain-aware Dijkstra/A* with reachable sets |
| 2 | `resolver.py` | one `resolve_roll` collecting all adv/disadv; damage/resist; legendary resistance; concentration |
| 3 | `actions.py` | factored `(action, target, implied-movement)` bundles + movement intents = the legal-action mask |
| 3 | `observation.py` | structured XML observation (statblock, combatants, terrain, enumerated legal actions) |
| 3 | `env.py` | `CombatEnv.reset/step` (manual or single-agent-with-opponent modes) |
| 4 | `opponents.py` | utility heuristic policy with capability tiers T0–T4 and a softmax-τ knob |
| 4 | `scenario.py` | scenario = serialized state; generator with terrain/resource randomization |

### Opponent difficulty — two orthogonal knobs

Difficulty is a **capability tier** (a strict superset ladder of what the policy
reasons about) crossed with a **softmax temperature τ** over the resulting
utilities (lower τ = sharper exploitation; the hard extreme is τ→0 / argmax).

| Tier | Adds |
|-----:|------|
| T0 | random legal action |
| T1 | greedy expected raw damage, nearest target |
| T2 | target prioritization (focus low effective-HP / casters) |
| T3 | exploit weaknesses: resist/vuln matchups, dump-stat saves, skip immune conditions |
| T4 | resource economy: bank limited/recharge AoE for high-value moments |
| T5+ | *planned*: tempo/control, positioning, team coordination, expectimax/MCTS |

---

## Setup

Requires **Python ≥ 3.12**. The core engine depends only on `numpy`.

```bash
# from the repo root
python -m venv .venv && source .venv/bin/activate
pip install -e .        # installs dnd-rl (numpy); exposes `grid_env` and `environment` as importable packages
```

The notebooks additionally need the ML stack (`torch`, `transformers`, `trl`,
`datasets`, `tqdm`) — install those separately into the same environment.

### Data (5etools)

The simulator reads monster statblocks from
`5etools-src/data/bestiary/bestiary-mm.json`. This directory is **git-ignored**
(third-party content). Obtain the 5etools source/data and place it at
`5etools-src/` in the repo root before running anything that loads real monsters.
The unit tests use synthetic statblocks and run without it; integration tests that
need the Monster Manual JSON **skip** automatically when it is absent.

---

## Quickstart

### Play a fight yourself

No setup needed for a quick look — **[try it in the browser](https://website-9hu.pages.dev/demo/dnd-combat)**. To run locally:

The human endpoint shows the **exact** XML observation an agent sees and takes an
integer action id:

```bash
python play_grid_combat.py                                    # you drive the boss dragon
python play_grid_combat.py --boss "Young White Dragon" --party Knight Knight Scout
python play_grid_combat.py --control party --tier 2 --tau 0.2 --seed 7
python play_grid_combat.py --control both                     # drive every decider
```

### Drive it from code

```python
import random, json
from grid_env.env import CombatEnv
from grid_env.opponents import UtilityPolicy
from grid_env.scenario import generate_scenario

monsters = {m["name"]: m for m in json.load(open(
    "5etools-src/data/bestiary/bestiary-mm.json"))["monster"]}

boss  = monsters["Young White Dragon"]
party = [monsters["Knight"], monsters["Knight"], monsters["Scout"]]

rng      = random.Random(42)
scenario = generate_scenario(boss, party, rng)
opponent = UtilityPolicy(tier=2, tau=0.3, rng=random.Random(42))

env = CombatEnv(scenario, agent_faction="monster", opponent=opponent, rng=rng)
obs = env.reset()                      # XML observation with enumerated legal actions
while not env.done:
    action_id = my_policy(obs)         # pick a legal intent id
    obs, _, done, info = env.step(action_id)
    # reward = efficient_damage(info["step"]) + gamma * terminal_win_bonus(info["step"])
```

In single-agent mode, `step()` applies your action and then auto-plays every
non-agent decider until control returns to you or the fight ends. The reward
returned is always `0.0` by design — compute it from `info["step"]`.

---

## The agents

- **Heuristic opponents** (`dnd_combat_py/grid_env/opponents.py`) — the `UtilityPolicy` tier
  ladder above. Used as the built-in adversary and as a difficulty baseline.
- **MCTS planner** (`experiments/mcts/mcts_agent.ipynb`) — explicit lookahead that needs no
  shaped reward: roll out to a sparse win/loss or use a simple HP-differential heuristic
  as the leaf value. `bench_mcts.py` / `profile_mcts.py` validate and profile the
  geometry hot path (`legal_intents → cover/LoS`) this search hammers.
- **LLM baseline** (`experiments/llm_baseline/baseline_qwen_rust.ipynb`) — Qwen2.5-0.5B-Instruct
  against the Rust `dnd_combat` env. 32% LLM win rate vs 24% random; 100% parse success.
  XP-budget encounter construction, shuffled action IDs, full combat history in the prompt.
  This is the direct setup for GRPO policy training.
- **GRPO groundwork** (`experiments/grpo_groundwork/`) — four notebooks probing the base model's
  declarative D&D knowledge and comparing prompt formats (XML 92–94%, JSON 96%, NL 79–83%).
  Full SFT reaches 88% accuracy; LoRA 90% at 1/10th the training time. These are
  prerequisite experiments for GRPO, not combat policies.

---

## Rust engine (dnd_combat_rs)

A line-for-line port of `dnd_combat_py/grid_env` to Rust for throughput, intended for
batched training rollouts. Same reward-agnostic contract: `step` returns raw quantities.
Adds `arena.rs` (pre-allocated step memory), `batch.rs` (rayon-parallel rollouts), and
`bitgrid.rs` (bit-packed LoS) — extensions not present in the Python engine.

```bash
cd dnd_combat_rs
cargo test                       # run the Rust unit tests
cargo build --features training  # enable rayon-parallel batch rollouts (batch.rs)
```

Build the Python extension (exposes `CombatEnv` as `import dnd_combat`, a drop-in
for the Python env) with the `python` feature via your preferred PyO3 toolchain
(e.g. `maturin`):

```bash
cd dnd_combat_rs
maturin develop --features python   # or: cargo build --release --features python
```

---

## Testing

```bash
python -m pytest -q              # grid_env component + integration tests (77 tests)
cargo test --manifest-path dnd_combat_rs/Cargo.toml
```

Lint/format with ruff (config in `pyproject.toml`):

```bash
ruff check .
ruff format .
```

---

## Project layout at a glance

```
dnd_combat_py/         # Python engine (canonical)
  grid_env/            #   2D combat engine          — see dnd_combat_py/grid_env/README.md
  tests/               #   pytest suite for grid_env
dnd_combat_rs/         # Rust port + PyO3 bindings
experiments/
  mcts/                # MCTS planner + bench/profiler scripts
  mcts_rust/           # MCTS on Rust env (in progress)
  llm_baseline/        # LLM-on-Rust eval (the GRPO launch pad)
  grpo_groundwork/     # SFT/LoRA + prompt-format exploration
legacy/
  environment/         # legacy 1D env + LLM prompt formatter
  play_combat.py       # human-playable endpoint (legacy)
archive/               # frozen exploratory notebooks
play_grid_combat.py    # human-playable endpoint (canonical)
5etools-src/           # third-party data (git-ignored)
```

For the deep design rationale of the combat engine — action factoring, the
advantage resolver, the observation schema, and the GRPO training-loop sketch —
read [`dnd_combat_py/grid_env/README.md`](dnd_combat_py/grid_env/README.md).
