"""Troop entity state, target acquisition, movement, and separation physics."""

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

from config.game_config import (
    ARENA_HEIGHT,
    ARENA_WIDTH,
    BRIDGE_LEFT_X,
    BRIDGE_RIGHT_X,
    BRIDGE_WIDTH,
    RIVER_Y_MAX,
    RIVER_Y_MIN,
    CardDef,
)
from game.arena import clamp_to_arena, compute_waypoint, is_in_river, is_on_bridge


@dataclass
class Troop:
    """Represents a live troop unit on the arena."""

    entity_id: int
    player_id: int
    card_id: str
    x: float
    y: float
    vx: float
    vy: float
    max_hp: float
    hp: float
    damage: float
    attack_interval: float
    attack_range: float
    move_speed: float
    sight_range: float
    target_priority: str
    splash_radius: float
    projectile_speed: float
    knockback: float
    radius: float
    color_accent: Tuple[int, int, int]
    cooldown: float = 0.0
    attack_anim: float = 0.0
    facing_angle: float = 0.0
    target_kind: Optional[str] = None  # "troop" | "tower" | None
    target_id: Optional[str] = None    # str(entity_id) or tower_id

    @property
    def alive(self) -> bool:
        return self.hp > 0.0

    @property
    def hp_ratio(self) -> float:
        return max(0.0, min(1.0, self.hp / self.max_hp)) if self.max_hp > 0 else 0.0

    def apply_damage(self, amount: float) -> float:
        if not self.alive or amount <= 0.0:
            return 0.0
        before = self.hp
        self.hp = max(0.0, self.hp - amount)
        return before - self.hp

    @classmethod
    def from_card(
        cls,
        entity_id: int,
        player_id: int,
        card_def: CardDef,
        x: float,
        y: float,
    ) -> "Troop":
        facing = -math.pi / 2 if player_id == 0 else math.pi / 2
        return cls(
            entity_id=entity_id,
            player_id=player_id,
            card_id=card_def.card_id,
            x=x,
            y=y,
            vx=0.0,
            vy=0.0,
            max_hp=card_def.hp,
            hp=card_def.hp,
            damage=card_def.damage,
            attack_interval=card_def.attack_interval,
            attack_range=card_def.attack_range,
            move_speed=card_def.move_speed,
            sight_range=card_def.sight_range,
            target_priority=card_def.target_priority,
            splash_radius=card_def.splash_radius,
            projectile_speed=card_def.projectile_speed,
            knockback=card_def.knockback,
            radius=card_def.radius,
            color_accent=card_def.color_accent,
            facing_angle=facing,
        )


def select_troop_target(
    troop: Troop,
    enemy_troops: List[Troop],
    enemy_towers: List[object],
) -> Tuple[Optional[str], Optional[str], float, float, float]:
    """
    Pick the highest-priority target for `troop`.

    Returns:
        (target_kind, target_id, target_x, target_y, edge_distance)
    """
    best_troop: Optional[Troop] = None
    best_troop_dist = float("inf")

    if troop.target_priority != "buildings":
        for et in enemy_troops:
            if not et.alive:
                continue
            center_dist = math.hypot(et.x - troop.x, et.y - troop.y)
            edge_dist = max(0.0, center_dist - et.radius)
            if center_dist <= troop.sight_range and edge_dist < best_troop_dist:
                best_troop_dist = edge_dist
                best_troop = et

    best_tower = None
    best_tower_dist = float("inf")
    for tower in enemy_towers:
        if not tower.alive:
            continue
        center_dist = math.hypot(tower.x - troop.x, tower.y - troop.y)
        edge_dist = max(0.0, center_dist - tower.radius)
        if edge_dist < best_tower_dist:
            best_tower_dist = edge_dist
            best_tower = tower

    # If a troop is already in attack range or closer than sight range, fight troop unless buildings-only
    if best_troop is not None:
        if best_tower is None or best_troop_dist <= troop.attack_range or best_troop_dist <= best_tower_dist + 1.5:
            return "troop", str(best_troop.entity_id), best_troop.x, best_troop.y, best_troop_dist

    if best_tower is not None:
        return "tower", best_tower.tower_id, best_tower.x, best_tower.y, best_tower_dist

    return None, None, troop.x, troop.y, float("inf")


def move_troops_step(troops: List[Troop], towers: List[object], dt: float) -> None:
    """Update positions for troops that are not currently in attack range of their target."""
    # Movement step along target/bridge path
    for troop in troops:
        if not troop.alive:
            continue
        if troop.cooldown > 0.0:
            troop.cooldown = max(0.0, troop.cooldown - dt)
        if troop.attack_anim > 0.0:
            troop.attack_anim = max(0.0, troop.attack_anim - dt * 3.0)

    # Separation between overlapping alive troops
    n = len(troops)
    sep_x = [0.0] * n
    sep_y = [0.0] * n
    for i in range(n):
        ti = troops[i]
        if not ti.alive:
            continue
        for j in range(i + 1, n):
            tj = troops[j]
            if not tj.alive:
                continue
            dx = ti.x - tj.x
            dy = ti.y - tj.y
            dist = math.hypot(dx, dy)
            min_sep = ti.radius + tj.radius
            if dist < min_sep:
                if dist < 1e-4:
                    dx, dy, dist = 0.02 * ((i % 3) - 1), 0.02 * ((j % 3) - 1), 0.028
                overlap = min_sep - dist
                # Heavier units (larger radius) resist push more
                wi = tj.radius / (ti.radius + tj.radius)
                wj = ti.radius / (ti.radius + tj.radius)
                push = min(0.25, overlap * 0.45)
                nx, ny = dx / dist, dy / dist
                sep_x[i] += nx * push * wi
                sep_y[i] += ny * push * wi
                sep_x[j] -= nx * push * wj
                sep_y[j] -= ny * push * wj

    for idx, troop in enumerate(troops):
        if not troop.alive:
            continue

        nx = troop.x + troop.vx * dt + sep_x[idx]
        ny = troop.y + troop.vy * dt + sep_y[idx]

        # Enforce river banks unless crossing on a bridge
        if is_in_river(ny) and not is_on_bridge(nx, margin=-troop.radius * 0.35):
            # If already on river boundary, slide horizontally toward nearest bridge
            if troop.y < RIVER_Y_MIN:
                ny = RIVER_Y_MIN - 0.05
            elif troop.y > RIVER_Y_MAX:
                ny = RIVER_Y_MAX + 0.05
            else:
                # Inside river horizontally displaced -> snap inside bridge corridor
                bx = BRIDGE_LEFT_X if abs(nx - BRIDGE_LEFT_X) < abs(nx - BRIDGE_RIGHT_X) else BRIDGE_RIGHT_X
                half = BRIDGE_WIDTH * 0.5 - troop.radius * 0.35
                nx = max(bx - half, min(bx + half, nx))

        # Keep troops outside standing tower centers
        for tower in towers:
            if not tower.alive:
                continue
            dx = nx - tower.x
            dy = ny - tower.y
            dist = math.hypot(dx, dy)
            min_dist = tower.radius + troop.radius * 0.85
            if dist < min_dist:
                if dist < 1e-4:
                    dx, dy, dist = 0.0, 1.0 if troop.player_id == 0 else -1.0, 1.0
                nx = tower.x + (dx / dist) * min_dist
                ny = tower.y + (dy / dist) * min_dist

        troop.x, troop.y = clamp_to_arena(nx, ny, margin=troop.radius + 0.1)


def steer_troop_toward(troop: Troop, target_x: float, target_y: float) -> None:
    """Set troop velocity toward waypoint avoiding river water."""
    wx, wy = compute_waypoint(troop.x, troop.y, target_x, target_y, troop.radius)
    dx = wx - troop.x
    dy = wy - troop.y
    dist = math.hypot(dx, dy)
    if dist > 1e-4:
        troop.vx = (dx / dist) * troop.move_speed
        troop.vy = (dy / dist) * troop.move_speed
        troop.facing_angle = math.atan2(dy, dx)
    else:
        troop.vx = 0.0
        troop.vy = 0.0
