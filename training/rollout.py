"""Rollout storage and Generalized Advantage Estimation (GAE) for PPO."""

from typing import Dict, Iterator

import numpy as np
import torch

from config.model_config import ModelConfig


class RolloutBuffer:
    """Fixed-horizon on-policy rollout buffer storing factorized masked transitions."""

    def __init__(self, capacity: int, model_config: ModelConfig):
        self.capacity = capacity
        self.cfg = model_config
        self.ptr = 0

        self.grids = np.zeros((capacity, model_config.grid_channels, model_config.grid_height, model_config.grid_width), dtype=np.float32)
        self.structured = np.zeros((capacity, model_config.structured_dim), dtype=np.float32)
        self.card_ids = np.zeros((capacity, 5), dtype=np.int64)

        self.action_type_masks = np.zeros((capacity, 2), dtype=bool)
        self.card_masks = np.zeros((capacity, model_config.hand_size), dtype=bool)
        self.spatial_masks = np.zeros((capacity, model_config.hand_size, model_config.y_bins, model_config.x_bins), dtype=bool)

        self.actions = np.zeros((capacity, 4), dtype=np.int64)
        self.log_probs = np.zeros((capacity,), dtype=np.float32)
        self.values = np.zeros((capacity,), dtype=np.float32)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)

        self.advantages = np.zeros((capacity,), dtype=np.float32)
        self.returns = np.zeros((capacity,), dtype=np.float32)

    def reset(self) -> None:
        self.ptr = 0

    def add(
        self,
        obs: Dict[str, np.ndarray],
        masks: Dict[str, np.ndarray],
        action_arr: np.ndarray,
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
    ) -> None:
        idx = self.ptr
        self.grids[idx] = obs["grid"]
        self.structured[idx] = obs["structured"]
        self.card_ids[idx] = obs["card_ids"]
        self.action_type_masks[idx] = masks["action_type_mask"]
        self.card_masks[idx] = masks["card_mask"]
        self.spatial_masks[idx] = masks["spatial_masks"]
        self.actions[idx] = action_arr
        self.log_probs[idx] = log_prob
        self.values[idx] = value
        self.rewards[idx] = reward
        self.dones[idx] = 1.0 if done else 0.0
        self.ptr += 1

    def compute_gae(self, last_value: float, gamma: float = 0.99, gae_lambda: float = 0.95) -> None:
        """Compute Generalized Advantage Estimation and value targets over collected steps."""
        n = self.ptr
        last_gae = 0.0
        for step in reversed(range(n)):
            next_non_terminal = 1.0 - self.dones[step]
            next_val = last_value if step == n - 1 else self.values[step + 1]
            delta = self.rewards[step] + gamma * next_val * next_non_terminal - self.values[step]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[step] = last_gae

        self.returns[:n] = self.advantages[:n] + self.values[:n]
        adv = self.advantages[:n]
        if n > 1:
            std = float(np.std(adv))
            if std > 1e-8:
                self.advantages[:n] = (adv - float(np.mean(adv))) / (std + 1e-8)

    def iterate_minibatches(
        self,
        minibatch_size: int,
        device: torch.device,
        rng: np.random.Generator,
    ) -> Iterator[tuple]:
        n = self.ptr
        indices = np.arange(n)
        rng.shuffle(indices)
        for start in range(0, n, minibatch_size):
            mb = indices[start : start + minibatch_size]
            yield (
                torch.as_tensor(self.grids[mb], dtype=torch.float32, device=device),
                torch.as_tensor(self.structured[mb], dtype=torch.float32, device=device),
                torch.as_tensor(self.card_ids[mb], dtype=torch.long, device=device),
                torch.as_tensor(self.action_type_masks[mb], dtype=torch.bool, device=device),
                torch.as_tensor(self.card_masks[mb], dtype=torch.bool, device=device),
                torch.as_tensor(self.spatial_masks[mb], dtype=torch.bool, device=device),
                torch.as_tensor(self.actions[mb], dtype=torch.long, device=device),
                torch.as_tensor(self.log_probs[mb], dtype=torch.float32, device=device),
                torch.as_tensor(self.advantages[mb], dtype=torch.float32, device=device),
                torch.as_tensor(self.returns[mb], dtype=torch.float32, device=device),
                torch.as_tensor(self.values[mb], dtype=torch.float32, device=device),
            )
