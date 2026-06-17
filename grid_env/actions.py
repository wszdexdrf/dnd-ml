"""Layer 3 (action space): factored intents + the legal-action mask.

The reachable set of a speed-30 creature is a ~113-square Chebyshev disc, so we
never expose raw destinations. Instead movement is folded into the action choice:
each viable ``(action, target)`` becomes a bundle whose minimal enabling path is
computed by the OA-aware planner and whose consequences (movement, provoked OAs,
end position, cover) are annotated. A small set of pure-movement intents
(Approach / Retreat / Disengage / TakeCover / Hold) covers move-without-attack
turns. The mask *is* the constrained-decoding mechanism: the model can only pick a
legal intent, and the effective branching factor stays small.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from grid_env.compiler import CompiledAction, Targeting
from grid_env.dice import average_damage
from grid_env.grid import Cover
from grid_env.pathfinding import PathResult, dijkstra
from grid_env.resolver import creature_distance

if TYPE_CHECKING:
    from grid_env.combatant import Combatant
    from grid_env.game import MarkovGame

Cell = tuple[int, int]


@dataclass
class Intent:
    """A single discrete turn choice presented to the agent."""

    kind: str                                  # attack | area | move | pass
    label: str
    destination: Cell | None = None            # where the actor ends the turn
    path: PathResult | None = None             # planner-resolved route
    target_id: str | None = None               # primary single target (attack)
    target_ids: list[str] = field(default_factory=list)  # area targets (enemies)
    ally_ids: list[str] = field(default_factory=list)     # allies caught in an area
    components: list[CompiledAction] = field(default_factory=list)  # attacks to resolve
    action: CompiledAction | None = None       # the underlying action (area/single)
    is_disengage: bool = False
    annotation: str = ""

    @property
    def provokers(self) -> list[str]:
        return self.path.provokers if self.path else []

    @property
    def move_cost(self) -> int:
        return self.path.cost if self.path else 0


def legal_intents(game: MarkovGame, actor: Combatant, legendary: bool = False) -> list[Intent]:
    """Enumerate the legal intents for ``actor`` this decision point.

    ``legendary=True`` restricts to the legendary-action menu used during other
    creatures' turns."""
    if not actor.is_alive:
        return []
    if not legendary and not actor.can_act():
        return []

    if legendary:
        return _legendary_intents(game, actor)

    budget = actor.effective_speed()
    blocked = _blocked_cells(game, actor)
    threat = enemy_threat_zones(game, actor)
    reach_map = dijkstra(game.grid, actor.position, actor.footprint, blocked, threat, budget)
    # the actor may also act from where it stands (zero-cost "path")
    reach_map[actor.position] = PathResult(cells=[actor.position], cost=0, provokers=[])

    enemies = [e for e in game.enemies_of(actor) if e.is_alive]
    intents: list[Intent] = []

    multiattack = next((a for a in actor.statblock.actions if a.is_multiattack), None)
    weapon_attacks = [a for a in actor.statblock.actions if a.is_attack and game.action_available(actor, a)]

    for enemy in enemies:
        intents.extend(_attack_intents(game, actor, enemy, reach_map, multiattack, weapon_attacks))

    # area / save actions (breath weapons etc.)
    for action in actor.statblock.actions:
        if not game.action_available(actor, action):
            continue
        if action.targeting == Targeting.AREA or (action.is_save and action.area_size):
            intents.extend(_area_intents(game, actor, action, enemies, reach_map))

    intents.extend(_movement_intents(game, actor, reach_map, enemies))
    return intents


# -- attack bundles --------------------------------------------------------


def _attack_intents(
    game: MarkovGame, actor: Combatant, enemy: Combatant,
    reach_map: dict[Cell, PathResult], multiattack: CompiledAction | None,
    weapon_attacks: list[CompiledAction],
) -> list[Intent]:
    intents: list[Intent] = []

    # If the monster has a Multiattack, model each parsed alternative routine as its
    # own bundle (best-effort; multiattack prose is hand-curated territory). A Dao's
    # "two fist attacks or two maul attacks" thus surfaces as two separate intents.
    if multiattack and weapon_attacks:
        options = multiattack.multiattack_options
        multi = len(options) > 1
        ranged_in_routine: set[str] = set()  # weapons already covered by a ranged branch
        if options:
            for option in options:
                comps = _resolve_option(option, weapon_attacks)
                if not comps:
                    continue
                if all(c.is_ranged for c in comps):
                    if _ranged_legal(game, actor, enemy, comps[0]):
                        intents.append(_make_attack_intent(
                            game, actor, enemy, actor.position, reach_map[actor.position],
                            comps, multiattack, _multiattack_label(comps, multi),
                        ))
                        ranged_in_routine.update(c.name for c in comps)
                    continue
                best = _best_melee_anchor(game, actor, enemy, comps, reach_map)
                if best is not None:
                    anchor, path, _ = best
                    intents.append(_make_attack_intent(
                        game, actor, enemy, anchor, path, comps, multiattack,
                        _multiattack_label(comps, multi),
                    ))
        else:
            # prose did not parse: fall back to one of each melee weapon
            melee_comps = [a for a in weapon_attacks if a.is_melee]
            if melee_comps:
                best = _best_melee_anchor(game, actor, enemy, melee_comps, reach_map)
                if best is not None:
                    anchor, path, _ = best
                    intents.append(_make_attack_intent(
                        game, actor, enemy, anchor, path, melee_comps, multiattack, "Multiattack",
                    ))
        # A creature may forgo Multiattack to make a single normal attack. Offer each
        # ranged weapon not already part of a ranged routine as a lone ranged attack
        # (e.g. a Goblin Boss throwing one javelin), labelled by the weapon itself.
        for action in weapon_attacks:
            if (action.is_ranged and action.name not in ranged_in_routine
                    and _ranged_legal(game, actor, enemy, action)):
                intents.append(_make_attack_intent(
                    game, actor, enemy, actor.position, reach_map[actor.position],
                    [action], action, action.name,
                ))
        return intents

    # otherwise, one bundle per usable weapon attack
    for action in weapon_attacks:
        if action.is_melee:
            best = _best_melee_anchor(game, actor, enemy, [action], reach_map)
            if best is not None:
                anchor, path, _ = best
                intents.append(_make_attack_intent(game, actor, enemy, anchor, path, [action], action, action.name))
        elif action.is_ranged and _ranged_legal(game, actor, enemy, action):
            intents.append(_make_attack_intent(
                game, actor, enemy, actor.position, reach_map[actor.position], [action], action, action.name,
            ))
    return intents


def _resolve_option(
    option: list[str], weapon_attacks: list[CompiledAction],
) -> list[CompiledAction]:
    """Resolve one parsed multiattack routine ("one bite, two claws") into the
    concrete, repeated weapon actions to roll. A generic "melee"/"ranged" marker
    (from prose like "two melee attacks") resolves to the hardest-hitting weapon of
    that kind, repeated per the parsed count. Keywords that match no usable weapon
    are dropped."""
    comps: list[CompiledAction] = []
    for keyword in option:
        if keyword in ("melee", "ranged"):
            rep = _representative_weapon(weapon_attacks, melee=keyword == "melee")
            if rep is not None:
                comps.append(rep)
            continue
        match = next((a for a in weapon_attacks if keyword in a.name.lower()), None)
        if match is not None:
            comps.append(match)
    return comps


def _representative_weapon(
    weapon_attacks: list[CompiledAction], melee: bool,
) -> CompiledAction | None:
    pool = [a for a in weapon_attacks if (a.is_melee if melee else a.is_ranged)]
    if not pool:
        return None
    return max(pool, key=lambda a: average_damage(a.damage_formula))


def _multiattack_label(comps: list[CompiledAction], multi: bool) -> str:
    """Label a multiattack bundle. With a single routine the plain "Multiattack" name
    suffices; competing routines are disambiguated by their distinct weapon names."""
    if not multi:
        return "Multiattack"
    names: list[str] = []
    for c in comps:
        if c.name not in names:
            names.append(c.name)
    return f"Multiattack ({'/'.join(names)})"


def _best_melee_anchor(
    game: MarkovGame, actor: Combatant, enemy: Combatant,
    comps: list[CompiledAction], reach_map: dict[Cell, PathResult],
) -> tuple[Cell, PathResult, CompiledAction] | None:
    reach = max(c.reach for c in comps)
    reach_sq = reach // 5
    best: tuple[Cell, PathResult, CompiledAction] | None = None
    best_key = (10**9, 10**9)
    for anchor, path in reach_map.items():
        if _anchor_in_reach(actor, anchor, enemy, reach_sq):
            key = (len(path.provokers), path.cost)  # prefer fewest OAs, then least movement
            if key < best_key:
                best_key = key
                best = (anchor, path, comps[0])
    return best


def _anchor_in_reach(actor: Combatant, anchor: Cell, enemy: Combatant, reach_sq: int) -> bool:
    for (ax, ay) in actor.occupied_cells(anchor):
        for (ex, ey) in enemy.occupied_cells():
            if max(abs(ax - ex), abs(ay - ey)) <= reach_sq:
                return True
    return False


def _ranged_legal(game: MarkovGame, actor: Combatant, enemy: Combatant, action: CompiledAction) -> bool:
    dist = creature_distance(actor, enemy)
    if dist > action.max_range:
        return False
    a_cell, e_cell = _nearest(actor, enemy)
    cover = game.grid.cover_between(a_cell, e_cell)
    return cover != Cover.TOTAL


def _make_attack_intent(
    game: MarkovGame, actor: Combatant, enemy: Combatant, anchor: Cell, path: PathResult,
    components: list[CompiledAction], action: CompiledAction, name: str,
) -> Intent:
    notes = []
    if path.cost:
        notes.append(f"move {path.cost} ft")
    if path.provokers:
        notes.append(f"provokes {len(path.provokers)} OA")
    ends_melee = _anchor_in_reach(actor, anchor, enemy, 1)
    notes.append("ends in melee" if ends_melee else "at range")
    label = f"{name} -> {enemy.name}"
    return Intent(
        kind="attack", label=label, destination=anchor, path=path,
        target_id=enemy.cid, components=components, action=action,
        annotation="; ".join(notes),
    )


# -- area bundles ----------------------------------------------------------


def _area_intents(
    game: MarkovGame, actor: Combatant, action: CompiledAction, enemies: list[Combatant],
    reach_map: dict[Cell, PathResult],
) -> list[Intent]:
    """One bundle per distinct set of enemies the area can catch, each from its
    cheapest enabling firing position. Repositioning is folded in (move-then-fire),
    so the agent can step into a cone / adjacency that catches more enemies rather
    than only firing from where it stands."""
    # aim direction only matters for cones/lines; emanations/spheres-on-self do not
    aims = [actor.position] if action.area_shape == "emanation" else [e.position for e in enemies]

    # frozenset(hit enemies) -> cheapest (cost, provokers, anchor, path, hit_e, hit_a, aim_name)
    best: dict[frozenset[str], tuple] = {}
    for aim in aims:
        aim_name = next((e.name for e in enemies if e.position == aim), enemies[0].name if enemies else "")
        for anchor, path in reach_map.items():
            hit_e, hit_a = _area_hits(game, actor, action, aim, origin=anchor)
            if not hit_e:
                continue
            # TODO: Include friendly fire (hit_a) in the deduplication key so that options
            # avoiding allies aren't eclipsed by slightly cheaper options that hit allies.
            # Instead, both are provided as choices
            key = frozenset(hit_e)
            cand = (path.cost, len(path.provokers))
            if key not in best or cand < (best[key][0], best[key][1]):
                best[key] = (path.cost, len(path.provokers), anchor, path, hit_e, hit_a, aim_name)

    # drop dominated options: a hit-set that is a strict subset of another reachable
    # hit-set costing no more movement is never worth offering.
    chosen = [v for v in best.values()
              if not any(frozenset(v[4]) < frozenset(o[4]) and o[0] <= v[0] for o in best.values())]

    intents: list[Intent] = []
    for cost, _prov, anchor, path, hit_e, hit_a, aim_name in chosen:
        names = ", ".join(game.by_id(c).name for c in hit_e)
        notes = [f"{len(hit_e)} target(s): {names}"]
        if cost:
            notes.append(f"move {cost} ft")
        if path.provokers:
            notes.append(f"provokes {len(path.provokers)} OA")
        if hit_a:
            notes.append(f"{len(hit_a)} ally hit")
        intents.append(Intent(
            kind="area", label=f"{action.name} ({action.area_size}ft {action.area_shape}) @ {aim_name}",
            action=action, target_ids=hit_e, ally_ids=hit_a, destination=anchor, path=path,
            annotation="; ".join(notes),
        ))
    return intents


def _area_hits(
    game: MarkovGame, actor: Combatant, action: CompiledAction, aim: Cell, origin: Cell | None = None,
) -> tuple[list[str], list[str]]:
    """Enemies/allies caught by ``action`` fired from ``origin`` (the actor's anchor;
    defaults to its current position) and aimed at ``aim``. Self-centered emanations
    ignore ``aim``; cones/lines emanate from ``origin`` toward ``aim``; spheres are
    centered on ``aim``. All visibility checks are footprint-aware so a Huge body is
    not occluded by terrain merely because its anchor corner is."""
    size_sq = (action.area_size or 0) // 5
    shape = action.area_shape or "sphere"
    enemies, allies = [], []
    a_cells = actor.occupied_cells(origin if origin is not None else actor.position)

    def visible(c: Combatant) -> bool:
        return any(game.grid.has_line_of_sight(ac, cc) for ac in a_cells for cc in c.occupied_cells())

    def caught(c: Combatant) -> bool:
        cell = c.position
        if shape == "emanation":
            # always centered on the actor's body, regardless of aim
            near = min(max(abs(ax - cx), abs(ay - cy))
                       for (ax, ay) in a_cells for (cx, cy) in c.occupied_cells())
            return near <= size_sq and visible(c)
        if shape in ("sphere", "radius", "cylinder", "cube"):
            center = aim
            if max(abs(cell[0] - center[0]), abs(cell[1] - center[1])) > size_sq:
                return False
            return game.grid.has_line_of_sight(center, cell)
        # cone / line: range + direction from the body cell nearest the aim
        apex = min(a_cells, key=lambda ac: max(abs(ac[0] - aim[0]), abs(ac[1] - aim[1])))
        adx, ady = aim[0] - apex[0], aim[1] - apex[1]
        cdx, cdy = cell[0] - apex[0], cell[1] - apex[1]
        if max(abs(cdx), abs(cdy)) > size_sq or (cdx == 0 and cdy == 0):
            return False
        if adx == 0 and ady == 0:
            return False
        dot = adx * cdx + ady * cdy
        mag = ((adx * adx + ady * ady) ** 0.5) * ((cdx * cdx + cdy * cdy) ** 0.5)
        if mag == 0:
            return False
        cos = dot / mag
        threshold = 0.92 if shape == "line" else 0.70  # line is narrow, cone ~45deg
        return cos >= threshold and game.grid.has_line_of_sight(apex, cell)

    for c in game.living_combatants():
        if c is actor:
            continue
        if caught(c):
            (enemies if c.faction != actor.faction else allies).append(c.cid)
    return enemies, allies


# -- pure movement intents -------------------------------------------------


def _movement_intents(
    game: MarkovGame, actor: Combatant, reach_map: dict[Cell, PathResult], enemies: list[Combatant]
) -> list[Intent]:
    intents: list[Intent] = [Intent(kind="pass", label="Hold position", destination=actor.position,
                                     path=reach_map.get(actor.position), annotation="no move, no action")]
    if actor.effective_speed() <= 0 or not enemies:
        return intents

    nearest = min(enemies, key=lambda e: creature_distance(actor, e))

    # Approach: for each enemy, the reachable cell that gets us closest to it (no
    # attack). Dedup by destination so identical moves are not listed twice.
    seen_dest: set[Cell] = {actor.position}
    for enemy in sorted(enemies, key=lambda e: creature_distance(actor, e)):
        approach = min(reach_map.items(), key=lambda kv: _anchor_distance(actor, kv[0], enemy))
        dest = approach[0]
        if dest in seen_dest:
            continue
        if _anchor_distance(actor, dest, enemy) >= _anchor_distance(actor, actor.position, enemy):
            continue  # cannot get any closer to this enemy
        seen_dest.add(dest)
        intents.append(Intent(kind="move", label=f"Approach {enemy.name}", destination=dest,
                              path=approach[1], annotation=f"move {approach[1].cost} ft toward {enemy.name}"))

    # Retreat: maximize distance from nearest enemy
    retreat = max(reach_map.items(),
                  key=lambda kv: _anchor_distance(actor, kv[0], nearest))
    if retreat[0] != actor.position:
        rp = retreat[1]
        ann = f"move {rp.cost} ft away"
        if rp.provokers:
            ann += f"; provokes {len(rp.provokers)} OA"
        intents.append(Intent(kind="move", label=f"Retreat from {nearest.name}", destination=retreat[0],
                              path=rp, annotation=ann))
        # Disengage variant: same destination, costs the action, no OA
        if rp.provokers:
            intents.append(Intent(kind="move", label=f"Disengage + retreat from {nearest.name}",
                                  destination=retreat[0], path=rp, is_disengage=True,
                                  annotation=f"move {rp.cost} ft away, no OA (Disengage)"))

    # Take cover: for each enemy, the reachable cell that grants the most cover
    # from it. Considering every enemy (not just the nearest) lets the agent break
    # line of sight from a specific threat — e.g. duck behind a pillar relative to
    # the archer while staying exposed to the melee brute. Dedup identical moves.
    cover_names = {Cover.HALF: "half", Cover.THREE_QUARTERS: "3/4"}
    seen_cover_dest: set[Cell] = set()
    for enemy in enemies:
        cover_cell = _best_cover_cell(game, actor, reach_map, enemy)
        if cover_cell is None:
            continue
        dest, path, cover = cover_cell
        if dest == actor.position or dest in seen_cover_dest:
            continue
        seen_cover_dest.add(dest)
        intents.append(Intent(kind="move", label=f"Take cover from {enemy.name}", destination=dest,
                              path=path, annotation=f"move to {cover_names.get(cover, 'cover')} cover"))
    return intents


def _anchor_distance(actor: Combatant, anchor: Cell, enemy: Combatant) -> int:
    best = 10**9
    for (ax, ay) in actor.occupied_cells(anchor):
        for (ex, ey) in enemy.occupied_cells():
            best = min(best, max(abs(ax - ex), abs(ay - ey)))
    return best


def _best_cover_cell(game, actor, reach_map, enemy) -> tuple[Cell, PathResult, Cover] | None:
    """Reachable cell granting the most (non-total) cover from ``enemy``. Cover for
    every anchor is graded in one vectorized pass over the static occlusion grid."""
    if not reach_map:
        return None
    anchors = list(reach_map.keys())
    covers = game.grid.cover_from_anchors(np.asarray(anchors, dtype=np.int64), enemy.position)
    # eligible = not total cover; pick the highest, first-anchor-wins on ties (as before)
    scored = np.where(covers != int(Cover.TOTAL), covers, -1)
    best_idx = int(np.argmax(scored))
    if int(scored[best_idx]) <= int(Cover.NONE):
        return None
    anchor = anchors[best_idx]
    return (anchor, reach_map[anchor], Cover(int(covers[best_idx])))


# -- legendary actions -----------------------------------------------------


def _legendary_intents(game: MarkovGame, actor: Combatant) -> list[Intent]:
    intents: list[Intent] = []
    enemies = [e for e in game.enemies_of(actor) if e.is_alive]
    for action in actor.statblock.legendary_actions:
        if actor.legendary_actions_left < action.legendary_cost:
            continue
        if not game.action_available(actor, action):
            continue
        if action.is_attack:
            for enemy in enemies:
                if action.is_melee and creature_distance(actor, enemy) <= action.reach or action.is_ranged and _ranged_legal(game, actor, enemy, action):
                    intents.append(Intent(kind="attack", label=f"[Legendary] {action.name} -> {enemy.name}",
                                          target_id=enemy.cid, components=[action], action=action,
                                          destination=actor.position,
                                          annotation=f"costs {action.legendary_cost} legendary action(s)"))
        elif action.targeting == Targeting.AREA or action.is_save:
            for enemy in enemies:
                hit_e, hit_a = _area_hits(game, actor, action, enemy.position)
                if hit_e:
                    intents.append(Intent(kind="area", label=f"[Legendary] {action.name}",
                                          action=action, target_ids=hit_e, ally_ids=hit_a,
                                          destination=actor.position,
                                          annotation=f"costs {action.legendary_cost} LA; {len(hit_e)} target(s)"))
                    break
    return intents


# -- shared helpers --------------------------------------------------------


def enemy_threat_zones(game: MarkovGame, actor: Combatant) -> dict[str, set[Cell]]:
    """Cells each enemy threatens (can make an opportunity attack into). Only
    enemies that can act, have a melee attack, and still have their reaction."""
    zones: dict[str, set[Cell]] = {}
    for enemy in game.enemies_of(actor):
        if not enemy.can_act() or enemy.reaction_used:
            continue
        reach_sq = _max_melee_reach(enemy) // 5
        if reach_sq <= 0:
            continue
        cells: set[Cell] = set()
        for (ex, ey) in enemy.occupied_cells():
            for dx in range(-reach_sq, reach_sq + 1):
                for dy in range(-reach_sq, reach_sq + 1):
                    cells.add((ex + dx, ey + dy))
        zones[enemy.cid] = cells
    return zones


def _max_melee_reach(c: Combatant) -> int:
    reaches = [a.reach for a in c.statblock.actions if a.is_attack and a.is_melee]
    return max(reaches) if reaches else 5


def _blocked_cells(game: MarkovGame, actor: Combatant) -> set[Cell]:
    blocked: set[Cell] = set()
    for c in game.living_combatants():
        if c is actor:
            continue
        blocked.update(c.occupied_cells())
    return blocked


def _nearest(a: Combatant, b: Combatant) -> tuple[Cell, Cell]:
    best = 10**9
    pair = (a.position, b.position)
    for ca in a.occupied_cells():
        for cb in b.occupied_cells():
            d = max(abs(ca[0] - cb[0]), abs(ca[1] - cb[1]))
            if d < best:
                best = d
                pair = (ca, cb)
    return pair
