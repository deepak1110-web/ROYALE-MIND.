"""Legal action masking for factorized action distributions."""

from typing import Dict

import numpy as np

from config.game_config import CARD_DEFINITIONS
from config.model_config import ModelConfig
from game.arena import compute_legal_bin_grid
from game.state import CanonicalObservation


def compute_action_masks_from_obs(
    obs: CanonicalObservation,
    model_config: ModelConfig | None = None,
) -> Dict[str, np.ndarray]:
    """
    Compute exact boolean legal action masks from a CanonicalObservation.

    Works identically for both live GameEngine observations and Vision-adapted states!
    """
    cfg = model_config or ModelConfig()
    card_mask = np.zeros((cfg.hand_size,), dtype=bool)
    spatial_masks = np.zeros((cfg.hand_size, cfg.y_bins, cfg.x_bins), dtype=bool)

    # Lightweight stub objects so compute_legal_bin_grid can operate purely on CanonicalObservation
    class _TowerProxy:
        def __init__(self, tdict: dict):
            self.x = float(tdict["x"])
            self.y = float(tdict["y"])
            self.radius = float(tdict["radius"])
            self.alive = bool(tdict["alive"])

    enemy_by_role = {t["role"]: _TowerProxy(t) for t in obs.enemy_towers}
    all_towers = [_TowerProxy(t) for t in (obs.friendly_towers + obs.enemy_towers)]

    # Always use player_id=0 perspective since obs is already canonical!
    troop_grid = compute_legal_bin_grid(
        player_id=0,
        is_spell=False,
        enemy_towers_by_role=enemy_by_role,
        all_towers=all_towers,
        x_bins=cfg.x_bins,
        y_bins=cfg.y_bins,
    )
    spell_grid = np.ones((cfg.y_bins, cfg.x_bins), dtype=bool)

    for slot in range(min(cfg.hand_size, len(obs.hand_cards))):
        cid = obs.hand_cards[slot]
        cdef = CARD_DEFINITIONS.get(cid)
        if cdef is None:
            continue
        if obs.elixir + 1e-6 >= float(cdef.elixir_cost):
            card_mask[slot] = True
        spatial_masks[slot] = spell_grid if cdef.card_type == "spell" else troop_grid

    can_deploy = bool(card_mask.any())
    action_type_mask = np.array([True, can_deploy], dtype=bool)

    return {
        "action_type_mask": action_type_mask,   # (2,)
        "card_mask": card_mask,                 # (4,)
        "spatial_masks": spatial_masks,         # (4, 16, 9)
    }


def compute_action_masks(
    engine,
    player_id: int,
    model_config: ModelConfig | None = None,
) -> Dict[str, np.ndarray]:
    """Compute legal action masks directly from GameEngine state for `player_id`."""
    obs = engine.get_state(player_id)
    return compute_action_masks_from_obs(obs, model_config)
