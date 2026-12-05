"""Mode B: Real Clash Royale Computer Vision & Recommendation Companion."""

from vision.arena_detection import ArenaBounds, detect_arena_bounds
from vision.capture_android import AndroidCapture
from vision.capture_pc import PCScreenCapture
from vision.card_recognition import CardRecognizer
from vision.detector import ClashVisionPipeline
from vision.elixir_reader import estimate_elixir
from vision.state_adapter import vision_to_canonical_observation
from vision.troop_recognition import detect_troops_and_towers

__all__ = [
    "AndroidCapture",
    "ArenaBounds",
    "CardRecognizer",
    "ClashVisionPipeline",
    "PCScreenCapture",
    "detect_arena_bounds",
    "detect_troops_and_towers",
    "estimate_elixir",
    "vision_to_canonical_observation",
]
