"""Elixir bar fill-ratio and confidence estimation from bottom HUD."""

from typing import Optional, Tuple

import cv2
import numpy as np


def estimate_elixir(
    frame_bgr: np.ndarray,
    bar_roi: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[float, float, str]:
    """
    Estimate current elixir [0..10] from magenta/purple elixir bar pixels.

    Returns:
        (estimated_elixir, confidence_0_to_1, note)
    """
    H, W = frame_bgr.shape[:2]
    if bar_roi is not None:
        bx, by, bw, bh = bar_roi
    else:
        # Typical bottom HUD band above/inside card bar
        bx = int(W * 0.18)
        by = int(H * 0.80)
        bw = int(W * 0.64)
        bh = max(12, int(H * 0.08))

    bx = max(0, min(W - 2, bx))
    by = max(0, min(H - 2, by))
    bw = max(2, min(W - bx, bw))
    bh = max(2, min(H - by, bh))

    crop = frame_bgr[by : by + bh, bx : bx + bw]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    # Magenta / purple HSV range for Clash elixir bar
    purple_mask = cv2.inRange(hsv, (125, 65, 65), (168, 255, 255))
    col_hits = purple_mask.mean(axis=0) > 40.0  # columns containing purple pixels
    row_hits = purple_mask.mean(axis=1) > 20.0

    purple_fraction = float(purple_mask.mean() / 255.0)
    if not row_hits.any() or purple_fraction < 0.02:
        return 5.0, 0.10, "Elixir bar not clearly detected (default uncertain estimate 5.0)"

    active_cols = np.where(col_hits)[0]
    if len(active_cols) < 3:
        return 0.0, 0.25, "Very low elixir signal"

    # Leftmost to rightmost purple span estimates fill percentage
    rightmost = int(active_cols[-1]) + 1
    fill_ratio = float(np.clip(rightmost / max(1, bw), 0.0, 1.0))
    elixir_est = round(fill_ratio * 10.0, 1)

    # Confidence scales with continuity of purple segment
    continuity = float(len(active_cols) / max(1, rightmost))
    conf = float(np.clip(0.35 + 0.55 * continuity, 0.20, 0.90))
    return elixir_est, conf, "purple_bar_fill_ratio"
