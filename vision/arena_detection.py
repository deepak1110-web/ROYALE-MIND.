"""Arena boundary detection and coordinate normalization for real screenshots."""

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from config.game_config import ARENA_HEIGHT, ARENA_WIDTH


@dataclass
class ArenaBounds:
    """Detected pixel bounding box of the playable vertical arena + confidence."""

    x: int
    y: int
    w: int
    h: int
    confidence: float
    method: str

    def pixel_to_canonical(self, px: float, py: float) -> Tuple[float, float]:
        """Map pixel coordinates inside arena bounds into [0..18] x [0..32] space."""
        cx = ((px - self.x) / max(1, self.w)) * ARENA_WIDTH
        cy = ((py - self.y) / max(1, self.h)) * ARENA_HEIGHT
        cx = float(np.clip(cx, 0.0, ARENA_WIDTH))
        cy = float(np.clip(cy, 0.0, ARENA_HEIGHT))
        return cx, cy

    def canonical_to_pixel(self, cx: float, cy: float) -> Tuple[int, int]:
        px = int(self.x + (cx / ARENA_WIDTH) * self.w)
        py = int(self.y + (cy / ARENA_HEIGHT) * self.h)
        return px, py


def detect_arena_bounds(
    frame_bgr: np.ndarray,
    manual_roi: Optional[Tuple[int, int, int, int]] = None,
) -> ArenaBounds:
    """
    Detect playable arena rectangle using green turf + central river contrast heuristics,
    or apply calibrated manual ROI.
    """
    H, W = frame_bgr.shape[:2]
    if manual_roi is not None:
        rx, ry, rw, rh = manual_roi
        return ArenaBounds(x=rx, y=ry, w=rw, h=rh, confidence=0.98, method="calibrated_roi")

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # Green turf mask (typical Clash arena & ROYALE-MIND turf hues)
    green_mask = cv2.inRange(hsv, (32, 35, 35), (95, 255, 255))
    kernel = np.ones((7, 7), np.uint8)
    clean = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        # Merge top large turf contours (river splits top & bottom turf halves!)
        valid = [c for c in contours if cv2.contourArea(c) > (H * W * 0.03)]
        if valid:
            xs, ys, x2s, y2s = [], [], [], []
            for c in valid:
                x, y, w, h = cv2.boundingRect(c)
                xs.append(x)
                ys.append(y)
                x2s.append(x + w)
                y2s.append(y + h)
            bx = min(xs)
            by = min(ys)
            bw = max(x2s) - bx
            bh = max(y2s) - by
            aspect = bw / max(1.0, float(bh))
            # Arena is portrait (~9:16 = 0.56); score confidence by aspect closeness & coverage
            coverage = (bw * bh) / max(1.0, float(W * H))
            aspect_score = max(0.0, 1.0 - abs(aspect - 0.5625) / 0.6)
            conf = float(np.clip(0.35 + 0.45 * aspect_score + 0.2 * min(1.0, coverage * 2.0), 0.15, 0.92))
            return ArenaBounds(x=bx, y=by, w=bw, h=bh, confidence=conf, method="turf_segmentation")

    # Fallback portrait center crop (low confidence -> reported transparently!)
    target_h = int(H * 0.78)
    target_w = min(W, int(target_h * (ARENA_WIDTH / ARENA_HEIGHT)))
    bx = (W - target_w) // 2
    by = int(H * 0.04)
    return ArenaBounds(x=bx, y=by, w=target_w, h=target_h, confidence=0.25, method="portrait_fallback")
