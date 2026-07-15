from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from environment.action import Action
    from environment.action_resolver import ActionResult

MOVEMENT_INCREMENT = 5  # All movement in 5-ft increments


@dataclass(frozen=True)
class CombatAction:
    """A single discrete turn choice: movement + action bundled together.

    This is the unit of choice presented to an agent. It encodes both
    how much to move (and in which direction) and what action to take.
    """

    action: Action | None
    movement: int  # Feet toward target (positive = closer, negative = away)
    is_dash: bool = False
    is_disengage: bool = False
    stand_from_prone: bool = False
    label: str = ""

    @property
    def is_retreat(self) -> bool:
        """True if this action involves moving away from the target."""
        return self.movement < 0


@dataclass
class StepResult:
    """Result of executing a CombatAction within the environment."""

    action_result: ActionResult | None
    opportunity_attack: ActionResult | None
    distance_before: int
    distance_after: int
