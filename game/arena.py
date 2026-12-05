"""Arena geometry, coordinate transforms, legal deployment zones, and bridge pathfinding."""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from config.game_config import (
    ARENA_HEIGHT,
    ARENA_WIDTH,
    BRIDGE_LEFT_X,
    BRIDGE_RIGHT_X,
    BRIDGE_WIDTH,
    RIVER_CENTER_Y,
    RIVER_Y_MAX,
    RIVER_Y_MIN,
    TOWER_POSITIONS,
)


def world_to_canon(player_id: int, x: float, y: float) -> Tuple[float, float]:
    """Convert world (x, y) into canonical perspective where player_id is at bottom."""
    if player_id == 0:
        return float(x), float(y)
    return float(x), float(ARENA_HEIGHT - y)


def canon_to_world(player_id: int, cx: float, cy: float) -> Tuple[float, float]:
    """Convert canonical (cx, cy) back into world coordinates."""
    if player_id == 0:
        return float(cx), float(cy)
    return float(cx), float(ARENA_HEIGHT - cy)


def is_on_bridge(x: float, margin: float = 0.0) -> bool:
    """Return True if x lies within either the left or right bridge span."""
    half = BRIDGE_WIDTH * 0.5 + margin
    return (abs(x - BRIDGE_LEFT_X) <= half) or (abs(x - BRIDGE_RIGHT_X) <= half)


def is_in_river(y: float) -> bool:
    """Return True if y falls inside the river band."""
    return RIVER_Y_MIN <= y <= RIVER_Y_MAX


def nearest_bridge_x(x: float) -> float:
    """Return the X coordinate of whichever bridge is closer to x."""
    if abs(x - BRIDGE_LEFT_X) <= abs(x - BRIDGE_RIGHT_X):
        return BRIDGE_LEFT_X
    return BRIDGE_RIGHT_X


def clamp_to_arena(x: float, y: float, margin: float = 0.45) -> Tuple[float, float]:
    """Clamp coordinates inside playable arena borders."""
    return (
        max(margin, min(ARENA_WIDTH - margin, x)),
        max(margin, min(ARENA_HEIGHT - margin, y)),
    )


def get_unlocked_pockets(enemy_towers: Dict[str, object]) -> Tuple[bool, bool]:
    """Return (left_pocket_unlocked, right_pocket_unlocked) based on destroyed enemy princess towers."""
    left_tower = enemy_towers.get("left_princess")
    right_tower = enemy_towers.get("right_princess")
    left_unlocked = left_tower is not None and not getattr(left_tower, "alive", True)
    right_unlocked = right_tower is not None and not getattr(right_tower, "alive", True)
    return left_unlocked, right_unlocked


def is_legal_deployment_world(
    player_id: int,
    card_type: str,
    deployment_rule: str,
    wx: float,
    wy: float,
    all_towers: List[object],
    enemy_towers_by_role: Dict[str, object],
) -> bool:
    """Check whether (wx, wy) in world space is legal for deploying the given card."""
    if wx < 0.35 or wx > ARENA_WIDTH - 0.35 or wy < 0.35 or wy > ARENA_HEIGHT - 0.35:
        return False

    if deployment_rule == "anywhere" or card_type == "spell":
        return True

    # Convert to canonical perspective (friendly side is bottom: cy > RIVER_Y_MAX)
    cx, cy = world_to_canon(player_id, wx, wy)

    # Cannot deploy inside the river
    if RIVER_Y_MIN - 0.15 <= cy <= RIVER_Y_MAX + 0.15:
        return False

    # Check tower footprints (cannot spawn directly inside a standing tower)
    for tower in all_towers:
        if getattr(tower, "alive", False):
            dx = wx - tower.x
            dy = wy - tower.y
            if math.hypot(dx, dy) < (tower.radius + 0.30):
                return False

    # Base friendly territory
    if cy >= RIVER_Y_MAX + 0.15:
        return True

    # Pocket deployment when enemy Princess Tower(s) are destroyed
    left_unlocked, right_unlocked = get_unlocked_pockets(enemy_towers_by_role)
    if 10.5 <= cy <= RIVER_Y_MIN - 0.15:
        if left_unlocked and cx <= 9.0:
            return True
        if right_unlocked and cx >= 9.0:
            return True

    return False


def bin_to_canon_coords(
    x_bin: int,
    y_bin: int,
    x_bins: int = 9,
    y_bins: int = 16,
    is_spell: bool = False,
) -> Tuple[float, float]:
    """Map discrete spatial bins into clean canonical coordinates inside the bin."""
    cell_w = ARENA_WIDTH / x_bins
    cell_h = ARENA_HEIGHT / y_bins
    cx = (x_bin + 0.5) * cell_w
    cy = (y_bin + 0.5) * cell_h

    if not is_spell:
        # Nudge river-adjacent bin centers just outside the river bank so units never land in water
        if RIVER_Y_MIN - 0.2 <= cy <= RIVER_CENTER_Y:
            cy = RIVER_Y_MIN - 0.45
        elif RIVER_CENTER_Y < cy <= RIVER_Y_MAX + 0.2:
            cy = RIVER_Y_MAX + 0.55

    cx, cy = clamp_to_arena(cx, cy, margin=0.55)
    return cx, cy


def compute_legal_bin_grid(
    player_id: int,
    is_spell: bool,
    enemy_towers_by_role: Dict[str, object],
    all_towers: List[object],
    x_bins: int = 9,
    y_bins: int = 16,
) -> np.ndarray:
    """Return boolean (y_bins, x_bins) array of legal canonical deployment bins."""
    if is_spell:
        return np.ones((y_bins, x_bins), dtype=bool)

    grid = np.zeros((y_bins, x_bins), dtype=bool)
    deployment_rule = "anywhere" if is_spell else "friendly_zone"
    card_type = "spell" if is_spell else "troop"
    for yb in range(y_bins):
        for xb in range(x_bins):
            cx, cy = bin_to_canon_coords(xb, yb, x_bins, y_bins, is_spell=is_spell)
            wx, wy = canon_to_world(player_id, cx, cy)
            if is_legal_deployment_world(
                player_id, card_type, deployment_rule, wx, wy, all_towers, enemy_towers_by_role
            ):
                grid[yb, xb] = True
    return grid


def resolve_spawn_position(
    player_id: int,
    wx: float,
    wy: float,
    all_towers: List[object],
) -> Tuple[float, float]:
    """Nudge a troop spawn slightly outside standing tower footprints while staying inside legal borders."""
    wx, wy = clamp_to_arena(wx, wy, margin=0.5)
    for tower in all_towers:
        if getattr(tower, "alive", False):
            dx = wx - tower.x
            dy = wy - tower.y
            dist = math.hypot(dx, dy)
            min_dist = tower.radius + 0.45
            if dist < min_dist:
                if dist < 1e-4:
                    # Push toward center/front away from tower
                    dy = -1.0 if player_id == 0 else 1.0
                    dx = 0.0
                    dist = 1.0
                wx = tower.x + (dx / dist) * min_dist
                wy = tower.y + (dy / dist) * min_dist
    wx, wy = clamp_to_arena(wx, wy, margin=0.45)
    # Keep troops out of non-bridge river tiles
    if is_in_river(wy) and not is_on_bridge(wx):
        if player_id == 0:
            wy = RIVER_Y_MAX + 0.5
        else:
            wy = RIVER_Y_MIN - 0.5
    return wx, wy


def compute_waypoint(
    sx: float,
    sy: float,
    tx: float,
    ty: float,
    troop_radius: float = 0.4,
) -> Tuple[float, float]:
    """Compute intermediate movement waypoint so ground troops cross via bridges."""
    # Check if source and target are on opposite sides of the river
    s_top = sy < RIVER_Y_MIN
    s_bot = sy > RIVER_Y_MAX
    t_top = ty < RIVER_Y_MIN
    t_bot = ty > RIVER_Y_MAX

    crossing_needed = (s_top and t_bot) or (s_bot and t_top)
    if not crossing_needed:
        # If currently on a bridge and moving toward same-side target, move cleanly off bridge
        return tx, ty

    # Choose bridge closer to the troop (biased slightly toward target's lane)
    left_cost = math.hypot(sx - BRIDGE_LEFT_X, sy - RIVER_CENTER_Y) + 0.35 * abs(tx - BRIDGE_LEFT_X)
    right_cost = math.hypot(sx - BRIDGE_RIGHT_X, sy - RIVER_CENTER_Y) + 0.35 * abs(tx - BRIDGE_RIGHT_X)
    bx = BRIDGE_LEFT_X if left_cost <= right_cost else BRIDGE_RIGHT_X

    # If not yet aligned with the bridge corridor, head to the bridge entrance on current side
    corridor_half = max(0.35, BRIDGE_WIDTH * 0.5 - troop_radius * 0.5)
    if abs(sx - bx) > corridor_half:
        entry_y = (RIVER_Y_MIN - 0.35) if s_top else (RIVER_Y_MAX + 0.35)
        return bx, entry_y

    # Aligned with bridge: cross to opposite exit
    exit_y = (RIVER_Y_MAX + 0.45) if s_top else (RIVER_Y_MIN - 0.45)
    return bx, exit_y
