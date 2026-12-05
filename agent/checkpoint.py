"""Safe atomic checkpoint saving, validation, listing, and hot-reloadable loading."""

from dataclasses import asdict
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from config.model_config import ModelConfig, select_device
from agent.actor_critic import ActorCriticAgent


def save_checkpoint(
    agent: ActorCriticAgent,
    path: str | Path,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Atomically save model weights, config, and metadata to disk.
    Writing to a temporary file then replacing prevents live match readers from
    seeing a partially written checkpoint.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".pt.tmp")

    meta = dict(agent.metadata)
    if extra_metadata:
        meta.update(extra_metadata)
    meta["saved_at_utc"] = datetime.now(timezone.utc).isoformat()
    total_params, trainable_params = agent.network.count_parameters()
    meta["trainable_parameters"] = trainable_params
    meta["total_parameters"] = total_params

    payload = {
        "format_version": 1,
        "model_config": asdict(agent.config),
        "state_dict": agent.network.state_dict(),
        "metadata": meta,
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target)
    return target


def validate_checkpoint_file(path: str | Path) -> Dict[str, Any]:
    """Verify checkpoint integrity and return metadata without mutating live agents."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"Invalid checkpoint structure in {ckpt_path}")
    return {
        "path": str(ckpt_path),
        "name": ckpt_path.name,
        "size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 3),
        "metadata": payload.get("metadata", {}),
        "model_config": payload.get("model_config", {}),
    }


def load_checkpoint(
    path: str | Path,
    device: Optional[str] = None,
) -> ActorCriticAgent:
    """Load and validate a saved ActorCriticAgent checkpoint safely."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    resolved_device = device or select_device("auto")
    payload = torch.load(ckpt_path, map_location=resolved_device, weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"Corrupt or unsupported checkpoint: {ckpt_path}")

    cfg_dict = payload.get("model_config") or {}
    cfg = ModelConfig(**{k: tuple(v) if k == "cnn_channels" else v for k, v in cfg_dict.items()})
    agent = ActorCriticAgent(model_config=cfg, device=resolved_device)
    agent.network.load_state_dict(payload["state_dict"], strict=True)
    agent.network.eval()
    agent.metadata = dict(payload.get("metadata", {}))
    agent.metadata["loaded_from"] = str(ckpt_path)
    return agent


def list_checkpoints(checkpoints_dir: str | Path = "checkpoints") -> List[Dict[str, Any]]:
    """Return metadata summaries for all `.pt` checkpoints sorted newest-first."""
    base = Path(checkpoints_dir)
    if not base.exists():
        return []
    files = sorted(base.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    entries = []
    for f in files:
        try:
            entries.append(validate_checkpoint_file(f))
        except Exception as exc:
            entries.append(
                {
                    "path": str(f),
                    "name": f.name,
                    "size_mb": round(f.stat().st_size / (1024 * 1024), 3),
                    "metadata": {"error": str(exc)},
                }
            )
    return entries


def find_best_trained_checkpoint(checkpoints_dir: str | Path = "checkpoints") -> Optional[Path]:
    """Locate the highest-priority genuinely trained checkpoint if one exists."""
    base = Path(checkpoints_dir)
    if not base.exists():
        return None
    preferred_order = [
        "ppo_best.pt",
        "self_play_latest.pt",
        "ppo_latest.pt",
        "imitation_best.pt",
    ]
    for name in preferred_order:
        cand = base / name
        if cand.exists():
            return cand
    pts = sorted(base.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return pts[0] if pts else None
