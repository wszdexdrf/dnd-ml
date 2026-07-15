import cProfile
import pstats
import copy
import random
import json
import math
from grid_env.env import CombatEnv
from grid_env.scenario import generate_scenario
from grid_env.opponents import UtilityPolicy

from pathlib import Path
REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').exists())

# 1. Setup the environment and load monsters
try:
    with open(REPO_ROOT / '5etools-src/data/bestiary/bestiary-mm.json') as f:
        monsters_raw = json.load(f)['monster']
        monsters = {m['name']: m for m in monsters_raw}
except FileNotFoundError:
    print("Error: Please run this from the root directory where '5etools-src' is available.")
    exit(1)

boss = monsters['Young White Dragon']
party = [monsters['Knight'], monsters['Knight'], monsters['Scout']]

rng = random.Random(42)
scenario = generate_scenario(boss, party, rng)
opponent = UtilityPolicy(tier=2, tau=0.3, rng=random.Random(42))
env = CombatEnv(scenario, agent_faction='party', opponent=opponent, rng=rng)
env.reset()

# 2. Minimal MCTS Implementation for profiling
class Node:
    def __init__(self, state_env, parent=None, action=None):
        self.env = state_env
        self.parent = parent
        self.action = action
        self.children = []
        self.visits = 0
        self.value = 0.0
        # Initialize untried actions
        self.untried_actions = list(range(len(state_env.legal_actions())))
        
    def ucb(self, exploration_weight=1.414):
        if self.visits == 0: 
            return float('inf')
        return (self.value / self.visits) + exploration_weight * math.sqrt(math.log(self.parent.visits) / self.visits)

def rollout_heuristic(sim_env, agent_faction):
    agent_hp = sum(c.current_hp for c in sim_env.game.combatants if c.faction == agent_faction)
    enemy_hp = sum(c.current_hp for c in sim_env.game.combatants if c.faction != agent_faction)
    return agent_hp - enemy_hp

def run_mcts(root_env, num_iterations=5, max_depth=2):
    root = Node(root_env)
    if not root_env.legal_actions(): 
        return None
        
    for _ in range(num_iterations):
        node = root
        
        # Selection
        while not node.untried_actions and node.children:
            node = max(node.children, key=lambda c: c.ucb())
            
        # Expansion
        if node.untried_actions:
            action = node.untried_actions.pop()
            next_env = copy.deepcopy(node.env)
            next_env.step(action)
            child = Node(next_env, parent=node, action=action)
            node.children.append(child)
            node = child
            
        # Simulation (Rollout)
        sim_env = copy.deepcopy(node.env)
        depth = 0
        while not sim_env.done and depth < max_depth:
            actions = sim_env.legal_actions()
            if not actions: 
                sim_env.step(None)
            else: 
                sim_env.step(random.randrange(len(actions)))
            depth += 1
            
        reward = rollout_heuristic(sim_env, 'party')
        
        # Backpropagation
        while node is not None:
            node.visits += 1
            node.value += reward
            node = node.parent
            
    return max(root.children, key=lambda c: c.visits).action

# 3. Profiling Execution
print("Running MCTS Profiler (this will take ~15 seconds)...")

pr = cProfile.Profile()
pr.enable()

# We run 5 iterations with a shallow depth of 2. 
# Even this tiny search tree exposes the geometry bottleneck!
run_mcts(env, num_iterations=5, max_depth=2)

pr.disable()

# 4. Print Results
stats = pstats.Stats(pr)
stats.strip_dirs()
stats.sort_stats('cumtime')

print('\n--- TOP FUNCTIONS BY CUMULATIVE TIME ---')
stats.print_stats(30)
