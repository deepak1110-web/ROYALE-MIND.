"""Compact CNN + MLP Actor-Critic neural network built from scratch in PyTorch."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

from config.model_config import ModelConfig


class RoyaleMindNetwork(nn.Module):
    """
    Spatial CNN + Structured MLP + Card Embedding Actor-Critic Network.

    Architecture:
      1. Spatial CNN Encoder: (B, 12, 32, 18) -> feat_map (B, 64, 16, 9) + pooled (B, 128)
      2. Structured Feature Encoder: (B, 30) -> (B, 128)
      3. Card Embedding Layer: (B, 5) -> hand_embs (B, 4, 32) + summary (B, 64)
      4. Feature Fusion Network: 320 -> 256 -> 256
      5. Factorized Actor Heads:
           - action_type (wait / deploy)
           - card_slot (0..3, conditioned on hand embeddings)
           - y_bin (0..15, conditioned on spatial map + chosen card)
           - x_bin (0..8, conditioned on spatial map + chosen card + chosen y_bin)
      6. Critic Value Head: 256 -> 128 -> 1
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        self.config = config or ModelConfig()
        c1, c2, c3 = self.config.cnn_channels

        # 1. Spatial CNN encoder (32x18 -> 16x9 spatial resolution aligned with y_bins x x_bins)
        self.spatial_conv_backbone = nn.Sequential(
            nn.Conv2d(self.config.grid_channels, c1, kernel_size=3, padding=1),
            nn.GroupNorm(4, c1),
            nn.SiLU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, c2),
            nn.SiLU(),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.GroupNorm(8, c3),
            nn.SiLU(),
        )
        self.spatial_pool = nn.AdaptiveAvgPool2d((4, 2))
        self.spatial_fc = nn.Sequential(
            nn.Linear(c3 * 4 * 2, 128),
            nn.SiLU(),
        )

        # 2. Structured feature encoder
        sh = self.config.structured_hidden
        self.structured_encoder = nn.Sequential(
            nn.Linear(self.config.structured_dim, sh),
            nn.LayerNorm(sh),
            nn.SiLU(),
            nn.Linear(sh, sh),
            nn.SiLU(),
        )

        # 3. Card embedding layer
        ce = self.config.card_embed_dim
        self.card_embedding = nn.Embedding(self.config.card_vocab_size, ce)
        self.card_summary = nn.Sequential(
            nn.Linear(5 * ce, 64),
            nn.SiLU(),
        )

        # 4. Feature fusion network
        fh = self.config.fusion_hidden
        fusion_in = 128 + sh + 64
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, fh),
            nn.LayerNorm(fh),
            nn.SiLU(),
            nn.Linear(fh, fh),
            nn.SiLU(),
        )

        # 5. Factorized actor heads
        self.action_type_head = nn.Linear(fh, 2)
        self.card_slot_head = nn.Sequential(
            nn.Linear(fh + ce, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.spatial_cond_proj = nn.Sequential(
            nn.Linear(fh + ce, c3),
            nn.SiLU(),
        )
        self.spatial_logit_conv = nn.Sequential(
            nn.Conv2d(c3, 16, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        self.y_bias_head = nn.Sequential(
            nn.Linear(fh + ce, 64),
            nn.SiLU(),
            nn.Linear(64, self.config.y_bins),
        )

        # 6. Critic value head
        self.critic_head = nn.Sequential(
            nn.Linear(fh, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(mod.weight, gain=1.0)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        nn.init.orthogonal_(self.action_type_head.weight, gain=0.01)
        nn.init.orthogonal_(self.critic_head[-1].weight, gain=1.0)

    def encode_features(
        self,
        grid: torch.Tensor,
        structured: torch.Tensor,
        card_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run shared encoders and return (latent, spatial_feat_map, hand_embeddings)."""
        feat_map = self.spatial_conv_backbone(grid)  # (B, c3, 16, 9)
        pooled = self.spatial_pool(feat_map).flatten(1)
        spatial_vec = self.spatial_fc(pooled)

        struct_vec = self.structured_encoder(structured)

        all_card_embs = self.card_embedding(card_ids)  # (B, 5, ce)
        hand_embs = all_card_embs[:, : self.config.hand_size, :]
        card_vec = self.card_summary(all_card_embs.flatten(1))

        latent = self.fusion(torch.cat([spatial_vec, struct_vec, card_vec], dim=-1))
        return latent, feat_map, hand_embs

    def forward_value(
        self,
        grid: torch.Tensor,
        structured: torch.Tensor,
        card_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Estimate scalar state value V(s)."""
        latent, _, _ = self.encode_features(grid, structured, card_ids)
        return self.critic_head(latent).squeeze(-1)

    @staticmethod
    def _safe_mask(mask: torch.Tensor) -> torch.Tensor:
        """Guarantee at least one True entry per row to prevent degenerate distributions."""
        has_any = mask.any(dim=-1, keepdim=True)
        return torch.where(has_any, mask, torch.ones_like(mask))

    def forward_policy_and_value(
        self,
        grid: torch.Tensor,
        structured: torch.Tensor,
        card_ids: torch.Tensor,
        action_type_mask: torch.Tensor,
        card_mask: torch.Tensor,
        spatial_masks: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Evaluate or sample factorized masked actions and state value.

        Args:
            actions: Optional (B, 4) LongTensor [action_type, card_slot, x_bin, y_bin].
        Returns:
            Dictionary containing actions, log_probs, entropy, value, and component log_probs.
        """
        B = grid.shape[0]
        batch_idx = torch.arange(B, device=grid.device)

        latent, feat_map, hand_embs = self.encode_features(grid, structured, card_ids)
        value = self.critic_head(latent).squeeze(-1)

        # 1. Action type head (wait vs deploy)
        safe_type_mask = self._safe_mask(action_type_mask.bool())
        type_logits = self.action_type_head(latent).masked_fill(~safe_type_mask, -1e9)
        type_dist = Categorical(logits=type_logits)

        if actions is not None:
            a_type = actions[:, 0].long()
        elif deterministic:
            a_type = type_logits.argmax(dim=-1)
        else:
            a_type = type_dist.sample()
        lp_type = type_dist.log_prob(a_type)
        ent_type = type_dist.entropy()

        # 2. Card slot head (conditioned on each card's embedding)
        latent_exp = latent.unsqueeze(1).expand(-1, self.config.hand_size, -1)
        card_in = torch.cat([latent_exp, hand_embs], dim=-1)
        card_logits = self.card_slot_head(card_in).squeeze(-1)  # (B, 4)
        safe_card_mask = self._safe_mask(card_mask.bool())
        card_logits = card_logits.masked_fill(~safe_card_mask, -1e9)
        card_dist = Categorical(logits=card_logits)

        if actions is not None:
            a_card = actions[:, 1].long().clamp(0, self.config.hand_size - 1)
        elif deterministic:
            a_card = card_logits.argmax(dim=-1)
        else:
            a_card = card_dist.sample()
        lp_card = card_dist.log_prob(a_card)
        ent_card = card_dist.entropy()

        # 3. Spatial logit grid conditioned on chosen card
        chosen_card_emb = hand_embs[batch_idx, a_card]
        cond_vec = torch.cat([latent, chosen_card_emb], dim=-1)
        cond_bias = self.spatial_cond_proj(cond_vec).unsqueeze(-1).unsqueeze(-1)
        spatial_logits = self.spatial_logit_conv(feat_map + cond_bias).squeeze(1)  # (B, 16, 9)

        card_sp_mask = spatial_masks[batch_idx, a_card].bool()  # (B, 16, 9)

        # 4. Y bin distribution
        row_mask = self._safe_mask(card_sp_mask.any(dim=-1))  # (B, 16)
        y_logits = spatial_logits.mean(dim=-1) + self.y_bias_head(cond_vec)
        y_logits = y_logits.masked_fill(~row_mask, -1e9)
        y_dist = Categorical(logits=y_logits)

        if actions is not None:
            a_y = actions[:, 3].long().clamp(0, self.config.y_bins - 1)
        elif deterministic:
            a_y = y_logits.argmax(dim=-1)
        else:
            a_y = y_dist.sample()
        lp_y = y_dist.log_prob(a_y)
        ent_y = y_dist.entropy()

        # 5. X bin distribution conditioned on chosen y_bin
        x_mask = self._safe_mask(card_sp_mask[batch_idx, a_y, :])  # (B, 9)
        x_logits = spatial_logits[batch_idx, a_y, :].masked_fill(~x_mask, -1e9)
        x_dist = Categorical(logits=x_logits)

        if actions is not None:
            a_x = actions[:, 2].long().clamp(0, self.config.x_bins - 1)
        elif deterministic:
            a_x = x_logits.argmax(dim=-1)
        else:
            a_x = x_dist.sample()
        lp_x = x_dist.log_prob(a_x)
        ent_x = x_dist.entropy()

        is_deploy = (a_type == 1).float()
        total_log_prob = lp_type + is_deploy * (lp_card + lp_y + lp_x)
        p_deploy = type_dist.probs[:, 1]
        total_entropy = ent_type + p_deploy * (ent_card + ent_y + ent_x)

        out_actions = torch.stack([a_type, a_card, a_x, a_y], dim=-1)
        return {
            "actions": out_actions,
            "log_prob": total_log_prob,
            "entropy": total_entropy,
            "value": value,
            "type_logits": type_logits,
            "card_logits": card_logits,
            "y_logits": y_logits,
            "x_logits": x_logits,
            "lp_type": lp_type,
            "lp_card": lp_card,
            "lp_y": lp_y,
            "lp_x": lp_x,
        }

    def count_parameters(self) -> Tuple[int, int]:
        """Return (total_params, trainable_params)."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    def model_size_mb(self) -> float:
        """Approximate parameter + buffer memory footprint in megabytes."""
        num_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        num_bytes += sum(b.numel() * b.element_size() for b in self.buffers())
        return num_bytes / (1024.0 * 1024.0)
