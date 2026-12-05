"""Card slot recognition with optional template matching and uncertainty reporting."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config.game_config import CARD_IDS


class CardRecognizer:
    """
    Extracts the 4 hand card slots and matches against user templates if provided.

    When no confident template match exceeds `confidence_threshold`, explicitly returns
    `"unknown"` with low confidence rather than fabricating card identities.
    """

    def __init__(
        self,
        templates_dir: str | Path = "assets/card_templates",
        confidence_threshold: float = 0.58,
    ):
        self.templates_dir = Path(templates_dir)
        self.confidence_threshold = confidence_threshold
        self.templates: Dict[str, np.ndarray] = {}
        self.load_templates()

    def load_templates(self) -> None:
        self.templates.clear()
        if not self.templates_dir.exists():
            return
        for cid in CARD_IDS:
            for ext in (".png", ".jpg", ".jpeg"):
                p = self.templates_dir / f"{cid}{ext}"
                if p.exists():
                    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                    if img is not None:
                        self.templates[cid] = cv2.resize(img, (64, 76))
                        break

    def recognize_hand(
        self,
        frame_bgr: np.ndarray,
        hand_roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[Dict[str, object]]:
        """Detect 4 hand card slots and return [{slot, card_id, confidence, uncertain}]."""
        H, W = frame_bgr.shape[:2]
        if hand_roi is not None:
            hx, hy, hw, hh = hand_roi
        else:
            hx = int(W * 0.14)
            hy = int(H * 0.85)
            hw = int(W * 0.72)
            hh = max(24, int(H * 0.13))

        hx = max(0, min(W - 4, hx))
        hy = max(0, min(H - 4, hy))
        hw = max(4, min(W - hx, hw))
        hh = max(4, min(H - hy, hh))

        slot_w = hw // 4
        results: List[Dict[str, object]] = []
        for slot in range(4):
            sx = hx + slot * slot_w
            patch = frame_bgr[hy : hy + hh, sx : sx + slot_w]
            if patch.size == 0:
                results.append({"slot": slot, "card_id": "unknown", "confidence": 0.0, "uncertain": True})
                continue

            if not self.templates:
                results.append(
                    {
                        "slot": slot,
                        "card_id": "unknown",
                        "confidence": 0.15,
                        "uncertain": True,
                        "reason": "no_card_templates_loaded",
                    }
                )
                continue

            resized = cv2.resize(patch, (64, 76))
            best_cid = "unknown"
            best_score = -1.0
            for cid, tmpl in self.templates.items():
                res = cv2.matchTemplate(resized, tmpl, cv2.TM_CCOEFF_NORMED)
                score = float(res.max())
                if score > best_score:
                    best_score = score
                    best_cid = cid

            uncertain = best_score < self.confidence_threshold
            results.append(
                {
                    "slot": slot,
                    "card_id": "unknown" if uncertain else best_cid,
                    "confidence": round(max(0.0, best_score), 3),
                    "uncertain": uncertain,
                }
            )
        return results
