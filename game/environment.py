"""Gymnasium-compatible RL environment wrapping GameEngine and ObservationEncoder."""

from typing import Any, Callable, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from config.model_config import ModelConfig
from config.training_config import TrainingConfig
from game.engine import GameEngine
from game.state import Action, CanonicalObservation


class RoyaleMindEnv(gym.Env):
    """
    Gymnasium environment for training and evaluating ROYALE-MIND agents.

    Each `step(action)` applies player 0's decision, steps `decision_interval_ticks`
    physics ticks (while the opponent policy acts at the same cadence), and returns
    encoded observations + shaped reward + termination signals.
    """

    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(
        self,
        opponent_fn: Optional[Callable[[CanonicalObservation, GameEngine, int], Action]] = None,
        model_config: Optional[ModelConfig] = None,
        training_config: Optional[TrainingConfig] = None,
        render_mode: Optional[str] = None,
        player_id: int = 0,
    ):
        super().__init__()
        self.model_config = model_config or ModelConfig()
        self.training_config = training_config or TrainingConfig()
        self.decision_ticks = self.training_config.decision_interval_ticks
        self.render_mode = render_mode
        self.player_id = player_id
        self.opponent_id = 1 - player_id
        self.opponent_fn = opponent_fn

        self.engine = GameEngine(
            x_bins=self.model_config.x_bins,
            y_bins=self.model_config.y_bins,
        )

        # Lazy import to avoid circular dependency while keeping clean separation
        from agent.encoder import ObservationEncoder

        self.encoder = ObservationEncoder(self.model_config)

        # Factorized discrete action space: [action_type(2), card_slot(4), x_bin(9), y_bin(16)]
        self.action_space = spaces.MultiDiscrete(
            [2, self.model_config.hand_size, self.model_config.x_bins, self.model_config.y_bins]
        )

        self.observation_space = spaces.Dict(
            {
                "grid": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(
                        self.model_config.grid_channels,
                        self.model_config.grid_height,
                        self.model_config.grid_width,
                    ),
                    dtype=np.float32,
                ),
                "structured": spaces.Box(
                    low=-2.0,
                    high=2.0,
                    shape=(self.model_config.structured_dim,),
                    dtype=np.float32,
                ),
                "card_ids": spaces.MultiDiscrete([self.model_config.card_vocab_size] * 5),
            }
        )

        self._prev_enemy_hp: float = 0.0
        self._prev_friendly_hp: float = 0.0
        self._prev_crowns: int = 0
        self._prev_enemy_crowns: int = 0
        self._prev_wasted: float = 0.0

    def set_opponent(self, opponent_fn: Optional[Callable[[CanonicalObservation, GameEngine, int], Action]]) -> None:
        """Swap the opponent policy between episodes (e.g. for self-play)."""
        self.opponent_fn = opponent_fn

    def get_state(self, player_id: Optional[int] = None) -> CanonicalObservation:
        pid = self.player_id if player_id is None else player_id
        return self.engine.get_state(pid)

    def _encode_state(self, canon: CanonicalObservation) -> Dict[str, np.ndarray]:
        return self.encoder.encode(canon)

    def action_masks(self, player_id: Optional[int] = None) -> dict:
        from agent.action_mask import compute_action_masks

        pid = self.player_id if player_id is None else player_id
        return compute_action_masks(self.engine, pid, self.model_config)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[Dict[str, np.ndarray], dict]:
        super().reset(seed=seed)
        self.engine.reset(seed=seed)
        canon = self.engine.get_state(self.player_id)
        self._prev_enemy_hp = canon.enemy_tower_hp_total
        self._prev_friendly_hp = canon.friendly_tower_hp_total
        self._prev_crowns = canon.crowns
        self._prev_enemy_crowns = canon.enemy_crowns
        self._prev_wasted = canon.elixir_wasted
        obs = self._encode_state(canon)
        info = {
            "raw_state": canon,
            "masks": self.action_masks(self.player_id),
        }
        return obs, info

    def step(
        self,
        action: Any,
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, dict]:
        agent_action = self.engine._coerce_action(action)
        opp_action = Action.wait()
        if self.opponent_fn is not None:
            opp_canon = self.engine.get_state(self.opponent_id)
            opp_action = self.opponent_fn(opp_canon, self.engine, self.opponent_id)

        valid = self.engine.apply_action(self.player_id, agent_action)
        self.engine.apply_action(self.opponent_id, opp_action)

        for _ in range(self.decision_ticks):
            if self.engine.state.done:
                break
            self.engine.tick()

        canon = self.engine.get_state(self.player_id)
        reward = self._compute_reward(canon, valid)
        terminated = bool(canon.done)
        truncated = False

        obs = self._encode_state(canon)
        info = {
            "raw_state": canon,
            "masks": self.action_masks(self.player_id),
            "valid_action": valid,
            "winner": canon.winner,
            "end_reason": self.engine.state.end_reason,
            "crowns": canon.crowns,
            "enemy_crowns": canon.enemy_crowns,
            "tower_damage_dealt": canon.tower_damage_dealt,
            "elixir_spent": canon.elixir_spent,
            "elixir_wasted": canon.elixir_wasted,
            "invalid_actions": self.engine.state.players[self.player_id].invalid_actions,
            "elapsed_time": canon.elapsed_time,
        }
        return obs, float(reward), terminated, truncated, info

    def _compute_reward(self, canon: CanonicalObservation, valid_action: bool) -> float:
        # Tower HP differential reward (normalized by princess tower HP scale)
        enemy_dmg = max(0.0, self._prev_enemy_hp - canon.enemy_tower_hp_total)
        friendly_dmg = max(0.0, self._prev_friendly_hp - canon.friendly_tower_hp_total)
        crown_diff = (canon.crowns - self._prev_crowns) - (canon.enemy_crowns - self._prev_enemy_crowns)
        wasted_delta = max(0.0, canon.elixir_wasted - self._prev_wasted)

        self._prev_enemy_hp = canon.enemy_tower_hp_total
        self._prev_friendly_hp = canon.friendly_tower_hp_total
        self._prev_crowns = canon.crowns
        self._prev_enemy_crowns = canon.enemy_crowns
        self._prev_wasted = canon.elixir_wasted

        reward = (enemy_dmg - friendly_dmg) / 700.0
        reward += 1.5 * float(crown_diff)
        reward -= 0.03 * wasted_delta
        if not valid_action:
            reward -= 0.15

        if canon.done:
            if canon.winner == self.player_id:
                reward += 4.0
            elif canon.winner == self.opponent_id:
                reward -= 4.0

        return reward

    def render(self) -> None:
        self.engine.render()

    def close(self) -> None:
        self.engine.close()
