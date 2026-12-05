"""Combat resolution, projectile flight, spell AoE, knockback, and crown updates."""

import math
from typing import Dict, List

from config.game_config import ARENA_HEIGHT, ARENA_WIDTH, RIVER_Y_MAX, RIVER_Y_MIN
from game.arena import clamp_to_arena, is_in_river, is_on_bridge
from game.state import MatchState, Projectile, VisualEffect
from game.towers import Tower
from game.troops import Troop, select_troop_target, steer_troop_toward


def _find_troop(troops: List[Troop], entity_id: int) -> Troop | None:
    for t in troops:
        if t.entity_id == entity_id and t.alive:
            return t
    return None


def _find_tower(towers: List[Tower], tower_id: str) -> Tower | None:
    for tw in towers:
        if tw.tower_id == tower_id and tw.alive:
            return tw
    return None


def _damage_tower(state: MatchState, attacker_player_id: int, tower: Tower, dmg: float) -> None:
    actual = tower.apply_damage(dmg)
    if actual > 0.0:
        state.players[attacker_player_id].tower_damage_dealt += actual
        if not tower.alive:
            # Award crown to attacker and wake defender's King Tower
            state.players[attacker_player_id].crowns += 1
            defender_towers = state.players[tower.player_id].towers
            king = defender_towers.get("king")
            if king is not None and king.alive:
                king.active = True
            state.effects.append(
                VisualEffect(
                    kind="explosion",
                    x=tower.x,
                    y=tower.y,
                    radius=tower.radius * 2.1,
                    color=(255, 195, 75),
                    ttl=0.55,
                    max_ttl=0.55,
                )
            )


def resolve_troop_combat(state: MatchState) -> None:
    """Update target acquisition, movement steering, and melee/ranged troop attacks."""
    troops_by_player: Dict[int, List[Troop]] = {
        0: [t for t in state.troops if t.player_id == 0 and t.alive],
        1: [t for t in state.troops if t.player_id == 1 and t.alive],
    }
    towers_by_player: Dict[int, List[Tower]] = {
        0: list(state.players[0].towers.values()),
        1: list(state.players[1].towers.values()),
    }

    for troop in state.troops:
        if not troop.alive:
            continue
        enemy_id = 1 - troop.player_id
        enemy_troops = troops_by_player[enemy_id]
        enemy_towers = towers_by_player[enemy_id]

        t_kind, t_id, tx, ty, edge_dist = select_troop_target(troop, enemy_troops, enemy_towers)
        troop.target_kind = t_kind
        troop.target_id = t_id

        if t_kind is None:
            troop.vx = 0.0
            troop.vy = 0.0
            continue

        if edge_dist > troop.attack_range:
            steer_troop_toward(troop, tx, ty)
            continue

        # In attack range -> stop and strike when cooldown ready
        troop.vx = 0.0
        troop.vy = 0.0
        troop.facing_angle = math.atan2(ty - troop.y, tx - troop.x)

        if troop.cooldown > 0.0:
            continue

        troop.cooldown = troop.attack_interval
        troop.attack_anim = 1.0

        if troop.projectile_speed > 0.0:
            # Ranged attack -> spawn projectile
            dist = max(0.1, math.hypot(tx - troop.x, ty - troop.y))
            proj_kind = "spear" if troop.card_id == "spear_raiders" else "arrow"
            state.projectiles.append(
                Projectile(
                    proj_id=state.next_proj_id,
                    player_id=troop.player_id,
                    kind=proj_kind,
                    x=troop.x,
                    y=troop.y,
                    start_x=troop.x,
                    start_y=troop.y,
                    target_x=tx,
                    target_y=ty,
                    speed=troop.projectile_speed,
                    damage=troop.damage,
                    target_kind=t_kind,
                    target_id=t_id,
                    color=troop.color_accent,
                    total_dist=dist,
                )
            )
            state.next_proj_id += 1
        elif troop.splash_radius > 0.0:
            # 360-degree melee cleave (e.g. Cyclone Warden)
            for et in enemy_troops:
                if et.alive and math.hypot(et.x - troop.x, et.y - troop.y) <= (troop.splash_radius + et.radius):
                    et.apply_damage(troop.damage)
                    if troop.knockback > 0.0:
                        _apply_knockback(et, troop.x, troop.y, troop.knockback)
            for etw in enemy_towers:
                if etw.alive and etw.distance_to_point(troop.x, troop.y) <= troop.splash_radius:
                    _damage_tower(state, troop.player_id, etw, troop.damage)
            state.effects.append(
                VisualEffect(
                    kind="cleave",
                    x=troop.x,
                    y=troop.y,
                    radius=troop.splash_radius,
                    color=troop.color_accent,
                    ttl=0.25,
                    max_ttl=0.25,
                )
            )
        else:
            # Single-target melee
            if t_kind == "troop" and t_id is not None:
                target_troop = _find_troop(enemy_troops, int(t_id))
                if target_troop is not None:
                    target_troop.apply_damage(troop.damage)
            elif t_kind == "tower" and t_id is not None:
                target_tower = _find_tower(enemy_towers, t_id)
                if target_tower is not None:
                    _damage_tower(state, troop.player_id, target_tower, troop.damage)
            state.effects.append(
                VisualEffect(
                    kind="hit",
                    x=tx,
                    y=ty,
                    radius=0.55,
                    color=troop.color_accent,
                    ttl=0.16,
                    max_ttl=0.16,
                )
            )


def resolve_tower_combat(state: MatchState, dt: float) -> None:
    """Update tower target acquisition and projectile firing."""
    troops_by_player: Dict[int, List[Troop]] = {
        0: [t for t in state.troops if t.player_id == 0 and t.alive],
        1: [t for t in state.troops if t.player_id == 1 and t.alive],
    }

    for player_id in (0, 1):
        enemy_troops = troops_by_player[1 - player_id]
        for tower in state.players[player_id].towers.values():
            if not tower.alive or not tower.active:
                continue
            if tower.cooldown > 0.0:
                tower.cooldown = max(0.0, tower.cooldown - dt)

            # Keep locked target if still alive and in range
            target: Troop | None = None
            if tower.target_id is not None:
                cand = _find_troop(enemy_troops, tower.target_id)
                if cand is not None and tower.distance_to_point(cand.x, cand.y) <= tower.attack_range:
                    target = cand

            if target is None:
                best_d = float("inf")
                for et in enemy_troops:
                    d = tower.distance_to_point(et.x, et.y)
                    if d <= tower.attack_range and d < best_d:
                        best_d = d
                        target = et
                tower.target_id = target.entity_id if target is not None else None

            if target is not None and tower.cooldown <= 0.0:
                tower.cooldown = tower.attack_interval
                dist = max(0.1, math.hypot(target.x - tower.x, target.y - tower.y))
                color = (90, 185, 255) if player_id == 0 else (255, 110, 110)
                state.projectiles.append(
                    Projectile(
                        proj_id=state.next_proj_id,
                        player_id=player_id,
                        kind="tower_bolt",
                        x=tower.x,
                        y=tower.y,
                        start_x=tower.x,
                        start_y=tower.y,
                        target_x=target.x,
                        target_y=target.y,
                        speed=tower.projectile_speed,
                        damage=tower.damage,
                        target_kind="troop",
                        target_id=str(target.entity_id),
                        color=color,
                        total_dist=dist,
                    )
                )
                state.next_proj_id += 1


def _apply_knockback(troop: Troop, src_x: float, src_y: float, knockback: float) -> None:
    dx = troop.x - src_x
    dy = troop.y - src_y
    dist = math.hypot(dx, dy)
    if dist < 1e-4:
        dx, dy, dist = 0.0, (1.0 if troop.player_id == 0 else -1.0), 1.0
    nx = troop.x + (dx / dist) * knockback
    ny = troop.y + (dy / dist) * knockback
    if is_in_river(ny) and not is_on_bridge(nx):
        ny = RIVER_Y_MIN - 0.3 if troop.y < RIVER_Y_MIN else RIVER_Y_MAX + 0.3
    troop.x, troop.y = clamp_to_arena(nx, ny, margin=troop.radius + 0.1)


def resolve_projectiles(state: MatchState, dt: float) -> None:
    """Advance flying projectiles & spells and apply impact damage."""
    surviving: List[Projectile] = []
    for proj in state.projectiles:
        enemy_id = 1 - proj.player_id
        enemy_troops = [t for t in state.troops if t.player_id == enemy_id and t.alive]
        enemy_towers = list(state.players[enemy_id].towers.values())

        # Homing update for non-spell unit/tower projectiles
        if proj.kind != "fireball" and proj.target_id is not None:
            if proj.target_kind == "troop":
                tgt = _find_troop(enemy_troops, int(proj.target_id))
                if tgt is not None:
                    proj.target_x = tgt.x
                    proj.target_y = tgt.y
            elif proj.target_kind == "tower":
                tw = _find_tower(enemy_towers, proj.target_id)
                if tw is not None:
                    proj.target_x = tw.x
                    proj.target_y = tw.y

        dx = proj.target_x - proj.x
        dy = proj.target_y - proj.y
        dist = math.hypot(dx, dy)
        step_dist = proj.speed * dt

        if dist <= step_dist:
            # Impact!
            if proj.kind == "fireball" or proj.splash_radius > 0.0:
                for et in enemy_troops:
                    if math.hypot(et.x - proj.target_x, et.y - proj.target_y) <= (proj.splash_radius + et.radius):
                        et.apply_damage(proj.damage)
                        if proj.knockback > 0.0:
                            _apply_knockback(et, proj.target_x, proj.target_y, proj.knockback)
                for etw in enemy_towers:
                    if etw.alive and etw.distance_to_point(proj.target_x, proj.target_y) <= proj.splash_radius:
                        _damage_tower(state, proj.player_id, etw, proj.damage * proj.tower_damage_mult)
                state.effects.append(
                    VisualEffect(
                        kind="explosion",
                        x=proj.target_x,
                        y=proj.target_y,
                        radius=proj.splash_radius,
                        color=(255, 130, 50),
                        ttl=0.40,
                        max_ttl=0.40,
                    )
                )
            else:
                if proj.target_kind == "troop" and proj.target_id is not None:
                    tgt = _find_troop(enemy_troops, int(proj.target_id))
                    if tgt is not None:
                        tgt.apply_damage(proj.damage)
                elif proj.target_kind == "tower" and proj.target_id is not None:
                    tw = _find_tower(enemy_towers, proj.target_id)
                    if tw is not None:
                        _damage_tower(state, proj.player_id, tw, proj.damage)
                state.effects.append(
                    VisualEffect(
                        kind="hit",
                        x=proj.target_x,
                        y=proj.target_y,
                        radius=0.40,
                        color=proj.color,
                        ttl=0.14,
                        max_ttl=0.14,
                    )
                )
        else:
            proj.x += (dx / dist) * step_dist
            proj.y += (dy / dist) * step_dist
            total = max(0.1, math.hypot(proj.target_x - proj.start_x, proj.target_y - proj.start_y))
            traveled = math.hypot(proj.x - proj.start_x, proj.y - proj.start_y)
            proj.progress = min(1.0, traveled / total)
            surviving.append(proj)

    state.projectiles = surviving


def cleanup_dead_and_effects(state: MatchState, dt: float) -> None:
    """Remove dead troops and decay visual effects."""
    state.troops = [t for t in state.troops if t.alive]
    next_effects: List[VisualEffect] = []
    for ef in state.effects:
        ef.ttl -= dt
        if ef.ttl > 0.0:
            next_effects.append(ef)
    state.effects = next_effects
