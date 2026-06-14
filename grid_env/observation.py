"""Layer 3 (observation): structured XML, not prose.

Prior SFT work found structured formats dominate natural language under action
masking, so the observation is XML: the acting creature's statblock and
resources, every visible combatant (faction, position, distance, HP band,
conditions), nearby terrain, and the enumerated legal intents with their
annotated consequences. The agent replies with an intent id.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from environment.conditions import CONDITION_EFFECTS
from grid_env.resolver import creature_distance

if TYPE_CHECKING:
    from grid_env.actions import Intent
    from grid_env.combatant import Combatant
    from grid_env.game import MarkovGame


def hp_band(current: int, maximum: int) -> str:
    if current <= 0:
        return "down"
    r = current / maximum
    if r > 0.75:
        return "healthy"
    if r > 0.5:
        return "hurt"
    if r > 0.25:
        return "bloodied"
    return "critical"


def _conditions_str(c: Combatant) -> str:
    conds = c.condition_tracker.active_conditions
    if not conds:
        return "none"
    parts = []
    for cond in conds:
        eff = CONDITION_EFFECTS.get(cond.name)
        parts.append(f"{cond.name}({eff.describe()})" if eff else cond.name)
    return ", ".join(parts)


def render_observation(game: MarkovGame, actor: Combatant, intents: list[Intent], legendary: bool = False) -> str:
    lines: list[str] = ["<observation>"]
    lines.append(f"  <round>{game.round_number}</round>")
    if legendary:
        lines.append("  <phase>legendary_action_window</phase>")

    # acting creature
    lines.append(
        f'  <self name="{actor.name}" faction="{actor.faction}" '
        f'hp="{actor.current_hp}/{actor.max_hp}" ac="{actor.ac}" speed="{actor.effective_speed()}ft" '
        f'pos="{actor.position[0]},{actor.position[1]}" size="{actor.size}">'
    )
    lines.append(f"    <conditions>{_conditions_str(actor)}</conditions>")
    res = []
    if actor.statblock.legendary_action_budget:
        res.append(f"legendary_actions={actor.legendary_actions_left}")
    if actor.statblock.legendary_resistances:
        res.append(f"legendary_resistances={actor.legendary_resist_left}")
    for name, n in actor.action_uses.items():
        res.append(f"{name}={n}/day")
    for name, ready in actor.recharge_ready.items():
        res.append(f"{name}={'ready' if ready else 'recharging'}")
    if actor.concentrating_on:
        res.append(f"concentrating={actor.concentrating_on}")
    if res:
        lines.append(f"    <resources>{'; '.join(res)}</resources>")
    lines.append("  </self>")

    # other combatants
    lines.append("  <combatants>")
    for c in game.combatants:
        if c is actor or not c.is_alive:
            continue
        dist = creature_distance(actor, c)
        los = game.grid.has_line_of_sight(actor.position, c.position)
        lines.append(
            f'    <combatant name="{c.name}" faction="{c.faction}" '
            f'hp_band="{hp_band(c.current_hp, c.max_hp)}" ac="{c.ac}" '
            f'pos="{c.position[0]},{c.position[1]}" distance="{dist}ft" '
            f'line_of_sight="{str(los).lower()}" conditions="{_conditions_str(c)}"/>'
        )
    lines.append("  </combatants>")

    lines.append(_render_terrain(game))

    # legal intents (the mask)
    lines.append(f'  <legal_actions count="{len(intents)}">')
    for i, intent in enumerate(intents):
        lines.append(f'    <action id="{i}" label="{intent.label}" consequences="{intent.annotation}"/>')
    lines.append("  </legal_actions>")

    lines.append("  <task>Choose the best action by id. Reply with the integer id.</task>")
    lines.append("</observation>")
    return "\n".join(lines)


def _render_terrain(game: MarkovGame) -> str:
    """Summarize non-open tiles compactly so the model sees relevant terrain
    without a full grid dump."""
    feats: list[str] = []
    for cell, tile in sorted(game.grid._tiles.items()):
        kind = (
            "wall" if tile.blocks_los and not tile.passable and not tile.hazard
            else "hazard" if tile.hazard
            else "difficult" if tile.difficult
            else "obstacle"
        )
        feats.append(f"{kind}@{cell[0]},{cell[1]}")
    inner = ", ".join(feats) if feats else "open battlefield"
    return f'  <terrain grid="{game.grid.width}x{game.grid.height}">{inner}</terrain>'
