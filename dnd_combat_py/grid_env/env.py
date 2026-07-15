"""Layer 3 (agent interface): a Gym-like wrapper around the Markov game.

``reset(scenario) -> obs`` and ``step(action_id) -> (obs, reward, done, info)``.
The engine is reward-agnostic, so ``reward`` is always 0.0 here; the training loop
computes reward from the raw quantities in ``info`` (this is what lets you change
the reward / gamma / horizon without touching mechanics).

Two usage modes:
  * manual    — the caller drives whichever combatant is the current decider
                (used by the human-play endpoint and for monster-vs-monster eval).
  * single-agent — pass ``agent_faction`` and an ``opponent`` policy; ``step``
                applies the agent action and then auto-plays every non-agent
                decider until control returns to the agent or the fight ends.
"""

from __future__ import annotations

import random
from dataclasses import asdict
from typing import TYPE_CHECKING

from grid_env.actions import Intent
from grid_env.game import MarkovGame, StepInfo
from grid_env.observation import render_observation

if TYPE_CHECKING:
    from grid_env.combatant import Combatant
    from grid_env.opponents import UtilityPolicy
    from grid_env.scenario import Scenario


class CombatEnv:
    def __init__(
        self,
        scenario: Scenario,
        agent_faction: str | None = None,
        opponent: UtilityPolicy | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.scenario = scenario
        self.agent_faction = agent_faction
        self.opponent = opponent
        self.rng = rng or random.Random()
        self.game: MarkovGame | None = None
        self._intents: list[Intent] = []

    # -- lifecycle ----------------------------------------------------------

    def reset(self, scenario: Scenario | None = None) -> str:
        if scenario is not None:
            self.scenario = scenario
        self.game = self.scenario.make_game(rng=self.rng)
        if self.agent_faction is not None:
            self._autoplay_opponents()
        self._refresh()
        return self.observe()

    def _refresh(self) -> None:
        self._intents = self.game.legal_intents()

    # -- introspection ------------------------------------------------------

    @property
    def current(self) -> tuple[Combatant, bool]:
        return self.game.current_decider()

    def legal_actions(self) -> list[Intent]:
        return self._intents

    def observe(self) -> str:
        actor, legendary = self.game.current_decider()
        return render_observation(self.game, actor, self._intents, legendary=legendary)

    @property
    def done(self) -> bool:
        return self.game.is_over

    # -- stepping -----------------------------------------------------------

    def step(self, action_id: int | None) -> tuple[str, float, bool, dict]:
        intent = self._resolve_action_id(action_id)
        info = self.game.step(intent)
        infos = [info]

        if self.agent_faction is not None and not self.game.is_over:
            infos.extend(self._autoplay_opponents())

        self._refresh()
        done = self.game.is_over
        # reward is intentionally 0.0: the engine is reward-agnostic.
        return self.observe(), 0.0, done, {
            "step": asdict(info),
            "intermediate": [asdict(i) for i in infos[1:]],
            "winner_faction": self.game.winner_faction,
        }

    def _resolve_action_id(self, action_id: int | None) -> Intent | None:
        if action_id is None or not self._intents:
            return None
        if not (0 <= action_id < len(self._intents)):
            raise IndexError(f"action_id {action_id} out of range [0,{len(self._intents)})")
        return self._intents[action_id]

    def _autoplay_opponents(self) -> list[StepInfo]:
        """Advance through every decider not controlled by the agent."""
        infos: list[StepInfo] = []
        guard = 0
        while not self.game.is_over and guard < 1000:
            actor, legendary = self.game.current_decider()
            if actor.faction == self.agent_faction:
                break
            guard += 1
            intents = self.game.legal_intents()
            idx = self.opponent.choose(self.game, actor, intents) if (self.opponent and intents) else None
            infos.append(self.game.step(intents[idx] if idx is not None else None))
        return infos
