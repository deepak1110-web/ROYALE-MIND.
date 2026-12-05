"""PC screen capture via MSS and offline image loading for Mode B."""

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


class PCScreenCapture:
    """Captures PC monitor/window regions via `mss` or loads static screenshots for offline testing."""

    def __init__(self, monitor_index: int = 1, region: Optional[Dict[str, int]] = None):
        self.monitor_index = monitor_index
        self.region = region  # {"left": x, "top": y, "width": w, "height": h}

    def capture(self) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """Capture a BGR frame from screen. Returns (frame_bgr, error_message)."""
        try:
            import mss

            with mss.mss() as sct:
                if self.region is not None:
                    grab_target = self.region
                else:
                    monitors = sct.monitors
                    idx = min(self.monitor_index, len(monitors) - 1)
                    grab_target = monitors[idx]
                shot = sct.grab(grab_target)
                frame = np.array(shot, dtype=np.uint8)
                # BGRA -> BGR
                return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR), None
        except Exception as exc:
            return None, f"PC capture failed: {exc}"

    @staticmethod
    def load_image(image_path: str | Path) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """Load an uploaded or saved screenshot file in BGR format."""
        p = Path(image_path)
        if not p.exists():
            return None, f"Image file not found: {p}"
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            return None, f"Failed to decode image: {p}"
        return img, None

    @staticmethod
    def decode_bytes(raw_bytes: bytes) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """Decode raw uploaded image bytes (PNG/JPEG) into BGR array."""
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None, "Could not decode image bytes"
        return img, None
