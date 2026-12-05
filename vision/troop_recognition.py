"""Tower & troop detection via health-bar color segmentation with uncertainty reporting."""

from typing import Dict, List, Tuple

import cv2
import numpy as np

from vision.arena_detection import ArenaBounds


def _detect_hp_bars(
    arena_crop: np.ndarray,
    hsv_low: Tuple[int, int, int],
    hsv_high: Tuple[int, int, int],
    is_friendly: bool,
    bounds: ArenaBounds,
) -> List[Dict[str, object]]:
    hsv = cv2.cvtColor(arena_crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, hsv_low, hsv_high)
    kernel = np.ones((3, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections: List[Dict[str, object]] = []

    for c in contours:
        area = cv2.contourArea(c)
        if area < 24 or area > arena_crop.shape[0] * arena_crop.shape[1] * 0.08:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w < h * 1.1:
            continue  # HP bars are wider than tall

        px = bounds.x + x + w * 0.5
        py = bounds.y + y + h + 6.0  # unit stands slightly below its HP bar
        cx, cy = bounds.pixel_to_canonical(px, py)

        # Distinguish likely towers (fixed anchor neighborhoods & larger bars) vs mobile troops
        is_tower_zone = (
            (is_friendly and cy >= 23.0)
            or (not is_friendly and cy <= 9.0)
        ) and w >= max(16, arena_crop.shape[1] * 0.07)

        conf = float(np.clip(0.45 + 0.45 * min(1.0, area / 280.0), 0.25, 0.88))
        detections.append(
            {
                "kind": "tower_candidate" if is_tower_zone else "unknown_troop",
                "is_friendly": is_friendly,
                "card_id": "unknown",
                "x": round(cx, 2),
                "y": round(cy, 2),
                "bbox_px": [bounds.x + x, bounds.y + y, w, h],
                "hp_bar_width_px": w,
                "confidence": round(conf, 3),
                "uncertain_type": True,  # Troop class cannot be reliably known from HP bar alone
            }
        )
    return detections


def detect_troops_and_towers(
    frame_bgr: np.ndarray,
    bounds: ArenaBounds,
    min_confidence: float = 0.35,
) -> Dict[str, List[Dict[str, object]]]:
    """
    Detect friendly (blue/cyan) and enemy (red/orange) entities in the arena crop.

    Explicitly marks troop identities as `"unknown_troop"` when only health-bar/color
    evidence is available, preventing fabricated classifications.
    """
    H, W = frame_bgr.shape[:2]
    ax = max(0, min(W - 2, bounds.x))
    ay = max(0, min(H - 2, bounds.y))
    aw = max(2, min(W - ax, bounds.w))
    ah = max(2, min(H - ay, bounds.h))
    crop = frame_bgr[ay : ay + ah, ax : ax + aw]

    # Blue / cyan health bars (friendly)
    friendly_raw = _detect_hp_bars(crop, (95, 95, 85), (132, 255, 255), True, bounds)
    # Red health bars (two HSV wraparound lobes)
    red1 = _detect_hp_bars(crop, (0, 110, 85), (12, 255, 255), False, bounds)
    red2 = _detect_hp_bars(crop, (168, 110, 85), (180, 255, 255), False, bounds)

    friendly = [d for d in friendly_raw if d["confidence"] >= min_confidence]
    enemy = [d for d in (red1 + red2) if d["confidence"] >= min_confidence]

    return {
        "friendly_entities": friendly,
        "enemy_entities": enemy,
    }
