"""Neural network architecture, observation tensor dimensions, and device selection."""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class ModelConfig:
    """Configuration for the spatial+structured CNN+MLP Actor-Critic network."""

    # Spatial grid dimensions (channels, height=32, width=18)
    grid_channels: int = 12
    grid_height: int = 32
    grid_width: int = 18

    # Structured numerical feature vector size (documented in agent/encoder.py)
    structured_dim: int = 30

    # Card embedding configuration (8 cards + 1 unknown/empty token = 9)
    num_cards: int = 8
    card_vocab_size: int = 9
    card_embed_dim: int = 32
    hand_size: int = 4

    # Action space bins (each bin covers 2x2 arena tiles)
    x_bins: int = 9
    y_bins: int = 16

    # Network hidden dimensions (compact, < 10M parameters)
    cnn_channels: Tuple[int, int, int] = (32, 64, 64)
    structured_hidden: int = 128
    fusion_hidden: int = 256

    # Device preference: "auto" | "cuda" | "cpu"
    device_preference: str = "auto"


def select_device(preference: str = "auto") -> str:
    """Safely detect and verify CUDA availability, falling back to CPU on any error."""
    import torch

    if preference == "cpu":
        return "cpu"

    if torch.cuda.is_available():
        try:
            # Verify actual kernel execution on GPU (e.g. RTX 5050 Blackwell sm_120)
            probe = torch.zeros((2, 2), device="cuda", dtype=torch.float32)
            _ = (probe + 1.0).sum().item()
            return "cuda"
        except Exception:
            return "cpu"

    return "cpu"


def get_device_info() -> dict:
    """Return a diagnostic summary of PyTorch and GPU hardware support."""
    import torch

    cuda_available = torch.cuda.is_available()
    selected = select_device("auto")
    info = {
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version_compiled": torch.version.cuda,
        "selected_device": selected,
        "gpu_name": None,
        "vram_total_mb": None,
        "compute_capability": None,
    }
    if cuda_available:
        try:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["vram_total_mb"] = round(props.total_memory / (1024 * 1024), 1)
            info["compute_capability"] = f"{props.major}.{props.minor}"
        except Exception:
            pass
    return info
