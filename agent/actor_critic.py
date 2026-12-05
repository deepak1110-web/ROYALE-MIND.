"""High-level Actor-Critic wrapper handling numpy/torch conversion and benchmarking."""

import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from config.model_config import ModelConfig, select_device
from game.state import Action
from agent.network import RoyaleMindNetwork


class ActorCriticAgent:
    """Wraps RoyaleMindNetwork for clean single-observation action selection and batch evaluation."""

    def __init__(
        self,
        model_config: Optional[ModelConfig] = None,
        device: Optional[str] = None,
    ):
        self.config = model_config or ModelConfig()
        self.device = torch.device(device or select_device(self.config.device_preference))
        self.network = RoyaleMindNetwork(self.config).to(self.device)
        self.metadata: Dict[str, object] = {
            "training_stage": "untrained",
            "episodes_trained": 0,
            "ppo_updates": 0,
            "win_rate": None,
        }

    def _obs_to_tensors(
        self,
        obs: Dict[str, np.ndarray],
        masks: Dict[str, np.ndarray],
    ) -> Tuple[torch.Tensor, ...]:
        grid = torch.as_tensor(obs["grid"], dtype=torch.float32, device=self.device).unsqueeze(0)
        struct = torch.as_tensor(obs["structured"], dtype=torch.float32, device=self.device).unsqueeze(0)
        card_ids = torch.as_tensor(obs["card_ids"], dtype=torch.long, device=self.device).unsqueeze(0)

        t_mask = torch.as_tensor(masks["action_type_mask"], dtype=torch.bool, device=self.device).unsqueeze(0)
        c_mask = torch.as_tensor(masks["card_mask"], dtype=torch.bool, device=self.device).unsqueeze(0)
        sp_mask = torch.as_tensor(masks["spatial_masks"], dtype=torch.bool, device=self.device).unsqueeze(0)
        return grid, struct, card_ids, t_mask, c_mask, sp_mask

    @torch.no_grad()
    def act(
        self,
        obs: Dict[str, np.ndarray],
        masks: Dict[str, np.ndarray],
        deterministic: bool = False,
    ) -> Tuple[Action, float, float, float]:
        """
        Select a legal factorized Action for a single observation.

        Returns:
            (Action, log_prob, state_value, latency_ms)
        """
        t0 = time.perf_counter()
        was_training = self.network.training
        self.network.eval()
        try:
            tensors = self._obs_to_tensors(obs, masks)
            out = self.network.forward_policy_and_value(*tensors, deterministic=deterministic)
            act_arr = out["actions"][0].detach().cpu().numpy()
            action = Action(
                action_type=int(act_arr[0]),
                card_slot=int(act_arr[1]),
                x_bin=int(act_arr[2]),
                y_bin=int(act_arr[3]),
            )
            log_prob = float(out["log_prob"][0].item())
            value = float(out["value"][0].item())
        finally:
            if was_training:
                self.network.train()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return action, log_prob, value, latency_ms

    def get_architecture_report(self) -> dict:
        """Return parameter count, memory footprint, and architecture details."""
        total_p, train_p = self.network.count_parameters()
        return {
            "device": str(self.device),
            "total_parameters": total_p,
            "trainable_parameters": train_p,
            "model_size_mb": round(self.network.model_size_mb(), 3),
            "grid_shape": (self.config.grid_channels, self.config.grid_height, self.config.grid_width),
            "structured_dim": self.config.structured_dim,
            "x_bins": self.config.x_bins,
            "y_bins": self.config.y_bins,
            "metadata": dict(self.metadata),
        }
