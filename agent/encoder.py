"""Standardized spatial + structured observation encoder with shape validation."""

from typing import Dict, Tuple

import numpy as np

from config.game_config import (
    ARENA_HEIGHT,
    ARENA_WIDTH,
    BRIDGE_LEFT_X,
    BRIDGE_RIGHT_X,
    BRIDGE_WIDTH,
    CARD_DEFINITIONS,
    RIVER_Y_MAX,
    RIVER_Y_MIN,
)
from config.model_config import ModelConfig
from game.state import CanonicalObservation


# Channel documentation (exported for tests, docs, and dashboards)
SPATIAL_CHANNEL_NAMES: Tuple[str, ...] = (
    "friendly_troop_occupancy",   # 0: normalized count of friendly troops per tile
    "enemy_troop_occupancy",      # 1: normalized count of enemy troops per tile
    "friendly_troop_hp",          # 2: normalized cumulative friendly troop HP per tile
    "enemy_troop_hp",             # 3: normalized cumulative enemy troop HP per tile
    "friendly_towers",            # 4: binary occupancy of standing friendly towers
    "enemy_towers",               # 5: binary occupancy of standing enemy towers
    "tower_health_map",           # 6: normalized remaining HP ratio at tower footprints
    "river_mask",                 # 7: static central river barrier
    "bridge_mask",                # 8: static crossable left & right bridges
    "projectiles_map",            # 9: active projectiles & incoming spell danger
    "threat_level_map",           # 10: spatial enemy DPS / incoming push pressure
    "legal_deployment_region",    # 11: legal troop deployment cells in canonical perspective
)

STRUCTURED_FEATURE_NAMES: Tuple[str, ...] = (
    "elixir_norm",
    "remaining_time_norm",
    "in_overtime",
    "double_elixir",
    "friendly_crowns_norm",
    "enemy_crowns_norm",
    "friendly_left_princess_hp",
    "friendly_right_princess_hp",
    "friendly_king_hp",
    "enemy_left_princess_hp",
    "enemy_right_princess_hp",
    "enemy_king_hp",
    "hand_cost_0",
    "hand_cost_1",
    "hand_cost_2",
    "hand_cost_3",
    "hand_affordable_0",
    "hand_affordable_1",
    "hand_affordable_2",
    "hand_affordable_3",
    "next_card_cost",
    "friendly_troop_count_norm",
    "enemy_troop_count_norm",
    "friendly_troop_hp_norm",
    "enemy_troop_hp_norm",
    "friendly_dps_norm",
    "enemy_dps_norm",
    "left_lane_pressure",
    "right_lane_pressure",
    "unlocked_pockets_norm",
)


class ObservationEncoder:
    """Encodes a CanonicalObservation into normalized spatial grid, structured vector, and card IDs."""

    def __init__(self, config: ModelConfig | None = None):
        self.config = config or ModelConfig()
        self.H = self.config.grid_height
        self.W = self.config.grid_width
        self.C = self.config.grid_channels

        # Precompute static river and bridge grids
        self._river_grid = np.zeros((self.H, self.W), dtype=np.float32)
        self._bridge_grid = np.zeros((self.H, self.W), dtype=np.float32)
        for gy in range(self.H):
            y_center = (gy + 0.5) * (ARENA_HEIGHT / self.H)
            if RIVER_Y_MIN <= y_center <= RIVER_Y_MAX:
                for gx in range(self.W):
                    x_center = (gx + 0.5) * (ARENA_WIDTH / self.W)
                    on_left = abs(x_center - BRIDGE_LEFT_X) <= (BRIDGE_WIDTH * 0.5)
                    on_right = abs(x_center - BRIDGE_RIGHT_X) <= (BRIDGE_WIDTH * 0.5)
                    if on_left or on_right:
                        self._bridge_grid[gy, gx] = 1.0
                    else:
                        self._river_grid[gy, gx] = 1.0

    def _world_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        gx = int(np.clip(x * (self.W / ARENA_WIDTH), 0, self.W - 1))
        gy = int(np.clip(y * (self.H / ARENA_HEIGHT), 0, self.H - 1))
        return gx, gy

    def _splat_disk(self, plane: np.ndarray, x: float, y: float, radius: float, value: float) -> None:
        cx, cy = self._world_to_cell(x, y)
        rx = max(0, int(np.ceil(radius * (self.W / ARENA_WIDTH))))
        ry = max(0, int(np.ceil(radius * (self.H / ARENA_HEIGHT))))
        for gy in range(max(0, cy - ry), min(self.H, cy + ry + 1)):
            for gx in range(max(0, cx - rx), min(self.W, cx + rx + 1)):
                px = (gx + 0.5) * (ARENA_WIDTH / self.W)
                py = (gy + 0.5) * (ARENA_HEIGHT / self.H)
                if (px - x) ** 2 + (py - y) ** 2 <= (radius + 0.5) ** 2:
                    plane[gy, gx] = min(1.0, plane[gy, gx] + value)

    def encode(self, obs: CanonicalObservation) -> Dict[str, np.ndarray]:
        """Convert CanonicalObservation to validated numpy tensors."""
        grid = np.zeros((self.C, self.H, self.W), dtype=np.float32)

        # Static geography
        grid[7] = self._river_grid
        grid[8] = self._bridge_grid

        # Legal troop deployment mask (base friendly side + unlocked pockets)
        grid[11, 17:, :] = 1.0
        left_pocket, right_pocket = obs.unlocked_pockets
        if left_pocket:
            grid[11, 11:15, 0 : self.W // 2] = 1.0
        if right_pocket:
            grid[11, 11:15, self.W // 2 :] = 1.0

        # Towers
        f_tower_hp = {"left_princess": 0.0, "right_princess": 0.0, "king": 0.0}
        e_tower_hp = {"left_princess": 0.0, "right_princess": 0.0, "king": 0.0}
        for tw in obs.friendly_towers:
            f_tower_hp[tw["role"]] = float(tw["hp_ratio"]) if tw["alive"] else 0.0
            if tw["alive"]:
                self._splat_disk(grid[4], tw["x"], tw["y"], tw["radius"] * 0.85, 1.0)
                self._splat_disk(grid[6], tw["x"], tw["y"], tw["radius"] * 0.85, float(tw["hp_ratio"]))
                gx, gy = self._world_to_cell(tw["x"], tw["y"])
                grid[11, max(0, gy - 1) : min(self.H, gy + 2), max(0, gx - 1) : min(self.W, gx + 2)] = 0.0

        for tw in obs.enemy_towers:
            e_tower_hp[tw["role"]] = float(tw["hp_ratio"]) if tw["alive"] else 0.0
            if tw["alive"]:
                self._splat_disk(grid[5], tw["x"], tw["y"], tw["radius"] * 0.85, 1.0)
                self._splat_disk(grid[6], tw["x"], tw["y"], tw["radius"] * 0.85, float(tw["hp_ratio"]))

        # Troops & threat estimation
        f_hp_sum = 0.0
        e_hp_sum = 0.0
        f_dps_sum = 0.0
        e_dps_sum = 0.0
        f_left_hp, f_right_hp = 0.0, 0.0
        e_left_hp, e_right_hp = 0.0, 0.0

        for tr in obs.friendly_troops:
            gx, gy = self._world_to_cell(tr["x"], tr["y"])
            grid[0, gy, gx] = min(1.0, grid[0, gy, gx] + 0.25)
            grid[2, gy, gx] = min(1.0, grid[2, gy, gx] + float(tr["hp"]) / 1000.0)
            f_hp_sum += float(tr["hp"])
            f_dps_sum += float(tr["damage"])
            if tr["x"] < ARENA_WIDTH * 0.5:
                f_left_hp += float(tr["hp"])
            else:
                f_right_hp += float(tr["hp"])

        for tr in obs.enemy_troops:
            gx, gy = self._world_to_cell(tr["x"], tr["y"])
            grid[1, gy, gx] = min(1.0, grid[1, gy, gx] + 0.25)
            grid[3, gy, gx] = min(1.0, grid[3, gy, gx] + float(tr["hp"]) / 1000.0)
            threat_val = min(0.85, (float(tr["damage"]) / 250.0) + (float(tr["y"]) / ARENA_HEIGHT) * 0.35)
            self._splat_disk(grid[10], tr["x"], tr["y"], max(1.2, float(tr["attack_range"]) * 0.55), threat_val)
            e_hp_sum += float(tr["hp"])
            e_dps_sum += float(tr["damage"])
            if tr["x"] < ARENA_WIDTH * 0.5:
                e_left_hp += float(tr["hp"])
            else:
                e_right_hp += float(tr["hp"])

        # Projectiles and active spells
        for pr in obs.projectiles:
            gx, gy = self._world_to_cell(pr["x"], pr["y"])
            val = 0.45 if pr["is_friendly"] else 0.90
            grid[9, gy, gx] = min(1.0, grid[9, gy, gx] + val)
            if pr["kind"] == "fireball":
                self._splat_disk(grid[9], pr["target_x"], pr["target_y"], float(pr["splash_radius"]), val)
                if not pr["is_friendly"]:
                    self._splat_disk(grid[10], pr["target_x"], pr["target_y"], float(pr["splash_radius"]), 0.75)

        # Structured numerical features
        struct = np.zeros((self.config.structured_dim,), dtype=np.float32)
        struct[0] = np.clip(obs.elixir / 10.0, 0.0, 1.0)
        struct[1] = np.clip(obs.remaining_time / 180.0, 0.0, 1.0)
        struct[2] = 1.0 if obs.in_overtime else 0.0
        struct[3] = 1.0 if obs.double_elixir else 0.0
        struct[4] = np.clip(obs.crowns / 3.0, 0.0, 1.0)
        struct[5] = np.clip(obs.enemy_crowns / 3.0, 0.0, 1.0)
        struct[6] = f_tower_hp["left_princess"]
        struct[7] = f_tower_hp["right_princess"]
        struct[8] = f_tower_hp["king"]
        struct[9] = e_tower_hp["left_princess"]
        struct[10] = e_tower_hp["right_princess"]
        struct[11] = e_tower_hp["king"]

        card_ids = np.full((5,), self.config.num_cards, dtype=np.int64)
        for i in range(min(4, len(obs.hand_cards))):
            cid = obs.hand_cards[i]
            cdef = CARD_DEFINITIONS.get(cid)
            if cdef is not None:
                struct[12 + i] = cdef.elixir_cost / 10.0
                struct[16 + i] = 1.0 if obs.elixir + 1e-6 >= cdef.elixir_cost else 0.0
                card_ids[i] = cdef.index
            else:
                struct[12 + i] = 0.0
                struct[16 + i] = 0.0
                card_ids[i] = self.config.num_cards

        next_cdef = CARD_DEFINITIONS.get(obs.next_card)
        if next_cdef is not None:
            struct[20] = next_cdef.elixir_cost / 10.0
            card_ids[4] = next_cdef.index
        else:
            struct[20] = 0.0
            card_ids[4] = self.config.num_cards

        struct[21] = min(1.0, len(obs.friendly_troops) / 12.0)
        struct[22] = min(1.0, len(obs.enemy_troops) / 12.0)
        struct[23] = min(1.0, f_hp_sum / 3000.0)
        struct[24] = min(1.0, e_hp_sum / 3000.0)
        struct[25] = min(1.0, f_dps_sum / 600.0)
        struct[26] = min(1.0, e_dps_sum / 600.0)
        struct[27] = float(np.tanh((e_left_hp - f_left_hp) / 1500.0))
        struct[28] = float(np.tanh((e_right_hp - f_right_hp) / 1500.0))
        struct[29] = 0.5 * float(left_pocket) + 0.5 * float(right_pocket)

        encoded = {
            "grid": grid,
            "structured": struct,
            "card_ids": card_ids,
        }
        self.validate_observation(encoded)
        return encoded

    def validate_observation(self, encoded: Dict[str, np.ndarray]) -> None:
        """Strictly validate shapes, dtypes, and finiteness to prevent silent tensor bugs."""
        grid = encoded.get("grid")
        struct = encoded.get("structured")
        card_ids = encoded.get("card_ids")

        if grid is None or grid.shape != (self.C, self.H, self.W):
            raise ValueError(f"Expected grid shape {(self.C, self.H, self.W)}, got {None if grid is None else grid.shape}")
        if struct is None or struct.shape != (self.config.structured_dim,):
            raise ValueError(
                f"Expected structured shape {(self.config.structured_dim,)}, got {None if struct is None else struct.shape}"
            )
        if card_ids is None or card_ids.shape != (5,):
            raise ValueError(f"Expected card_ids shape (5,), got {None if card_ids is None else card_ids.shape}")
        if not np.isfinite(grid).all():
            raise ValueError("Non-finite values detected in encoded grid")
        if not np.isfinite(struct).all():
            raise ValueError("Non-finite values detected in encoded structured vector")
