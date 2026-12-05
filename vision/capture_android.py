"""Android ADB screenshot capture and optional scrcpy status helper."""

import shutil
import subprocess
from typing import List, Optional, Tuple

import cv2
import numpy as np


class AndroidCapture:
    """
    Captures screenshots from an Android device over ADB (`adb exec-out screencap -p`).

    Read-only observation only — never injects touch or input events automatically.
    """

    def __init__(self, device_serial: Optional[str] = None, adb_path: str = "adb"):
        self.device_serial = device_serial
        self.adb_path = adb_path

    def is_adb_available(self) -> bool:
        return shutil.which(self.adb_path) is not None

    def list_devices(self) -> Tuple[List[str], Optional[str]]:
        if not self.is_adb_available():
            return [], "adb executable not found in PATH"
        try:
            res = subprocess.run([self.adb_path, "devices"], capture_output=True, text=True, timeout=4)
            lines = [ln.strip() for ln in res.stdout.splitlines()[1:] if ln.strip()]
            devices = [ln.split()[0] for ln in lines if "device" in ln.split()[1:]]
            return devices, None
        except Exception as exc:
            return [], str(exc)

    def capture(self) -> Tuple[Optional[np.ndarray], Optional[str]]:
        if not self.is_adb_available():
            return None, "adb executable not found in PATH (connect device or use PC/Image mode)"
        cmd = [self.adb_path]
        if self.device_serial:
            cmd.extend(["-s", self.device_serial])
        cmd.extend(["exec-out", "screencap", "-p"])
        try:
            res = subprocess.run(cmd, capture_output=True, timeout=5)
            if res.returncode != 0 or not res.stdout:
                err = res.stderr.decode("utf-8", errors="ignore").strip()
                return None, err or "ADB screencap returned empty output"
            arr = np.frombuffer(res.stdout, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                return None, "Failed to decode PNG bytes from adb screencap"
            return img, None
        except Exception as exc:
            return None, f"ADB capture error: {exc}"
