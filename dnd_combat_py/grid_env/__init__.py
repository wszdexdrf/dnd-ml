"""2D multi-agent D&D 5e combat environment.

A deterministic, fully-serializable, multi-agent Markov game with a Gym-like
interface. The rules engine is strictly reward-agnostic: ``step`` returns raw
quantities in ``info`` and the training loop computes the reward. This keeps the
learning regime (reward shape, gamma schedule, horizon) tunable without touching
mechanics.

Layering (see design notes):
    Layer 0  compiler.py   5etools JSON -> typed CompiledAction
    Layer 1  grid.py, combatant.py, game.py   Markov-sufficient state
    Layer 2  resolver.py, pathfinding.py       rules engine
    Layer 3  actions.py, observation.py, env.py  agent interface
    Layer 4  opponents.py                        pluggable opponents
"""

from grid_env.combatant import Combatant
from grid_env.env import CombatEnv
from grid_env.game import MarkovGame
from grid_env.grid import Grid, Terrain
from grid_env.scenario import Scenario

__all__ = ["Combatant", "CombatEnv", "Grid", "MarkovGame", "Scenario", "Terrain"]
