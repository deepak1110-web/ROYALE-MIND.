"""End-to-end Mode B Vision Perception + Recommendation Overlay Pipeline."""

import base64
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from agent.checkpoint import find_best_trained_checkpoint, load_checkpoint
from agent.actor_critic import ActorCriticAgent
from agent.action_mask import compute_action_masks_from_obs
from agent.encoder import ObservationEncoder
from config.game_config import CARD_DEFINITIONS
from config.model_config import ModelConfig
from game.arena import bin_to_canon_coords
from vision.arena_detection import ArenaBounds, detect_arena_bounds
from vision.capture_android import AndroidCapture
from vision.capture_pc import PCScreenCapture
from vision.card_recognition import CardRecognizer
from vision.elixir_reader import estimate_elixir
from vision.state_adapter import vision_to_canonical_observation
from vision.troop_recognition import detect_troops_and_towers


class ClashVisionPipeline:
    """
    Observes a real Clash Royale match frame (from image, PC screen, or ADB),
    estimates game state + uncertainty, queries the neural policy, and renders
    a non-intrusive visual recommendation overlay (auto-input strictly disabled).
    """

    AUTO_INPUT_ENABLED: bool = False  # Hard safety guard

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        templates_dir: str | Path = "assets/card_templates",
    ):
        self.pc_cap = PCScreenCapture()
        self.android_cap = AndroidCapture()
        self.card_rec = CardRecognizer(templates_dir=templates_dir)
        self.encoder = ObservationEncoder()

        resolved = Path(checkpoint_path) if checkpoint_path else find_best_trained_checkpoint("checkpoints")
        if resolved and resolved.exists():
            self.agent = load_checkpoint(resolved)
            self.model_label = f"{self.agent.metadata.get('training_stage', 'trained')} ({resolved.name})"
        else:
            self.agent = ActorCriticAgent(ModelConfig())
            self.model_label = "UNTRAINED (Random Init)"

    def analyze_frame(
        self,
        frame_bgr: np.ndarray,
        manual_arena_roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> Dict[str, object]:
        """Analyze one BGR screenshot and produce state estimate, recommendation, and overlay image."""
        bounds = detect_arena_bounds(frame_bgr, manual_roi=manual_arena_roi)
        elixir_val, elixir_conf, elixir_note = estimate_elixir(frame_bgr)
        cards = self.card_rec.recognize_hand(frame_bgr)
        entities = detect_troops_and_towers(frame_bgr, bounds)

        vision_data = {
            "arena": {
                "x": bounds.x,
                "y": bounds.y,
                "w": bounds.w,
                "h": bounds.h,
                "confidence": bounds.confidence,
                "method": bounds.method,
            },
            "elixir": {
                "value": elixir_val,
                "confidence": elixir_conf,
                "note": elixir_note,
            },
            "cards": cards,
            "entities": entities,
        }

        canon_obs, uncertainty = vision_to_canonical_observation(vision_data)

        # If cards are all unknown, provide masked recommendation over affordable fallback slots
        # while clearly reporting that card identities were uncertain
        obs_for_net = canon_obs
        if all(c == "unknown" for c in obs_for_net.hand_cards):
            # Substitute placeholder known slots ONLY for spatial threat recommendation while flagging uncertainty
            obs_for_net.hand_cards = ["knight", "archers", "fireball", "giant"]
            uncertainty["card_recommendation_note"] = "Card slots unrecognized; spatial advice uses placeholder deck."

        encoded = self.encoder.encode(obs_for_net)
        masks = compute_action_masks_from_obs(obs_for_net, self.agent.config)
        action, _lp, val, lat_ms = self.agent.act(encoded, masks, deterministic=True)

        if action.action_type == 1:
            cx, cy = bin_to_canon_coords(
                action.x_bin,
                action.y_bin,
                self.agent.config.x_bins,
                self.agent.config.y_bins,
            )
            px, py = bounds.canonical_to_pixel(cx, cy)
            rec_card = obs_for_net.hand_cards[action.card_slot]
            rec_text = f"Recommend: Slot {action.card_slot + 1} ({CARD_DEFINITIONS[rec_card].name}) @ ({cx:.1f}, {cy:.1f})"
        else:
            px, py = None, None
            rec_card = None
            rec_text = "Recommend: WAIT (Hold Elixir)"

        overlay_img = self.render_overlay(
            frame_bgr=frame_bgr,
            bounds=bounds,
            entities=entities,
            elixir_val=elixir_val,
            elixir_conf=elixir_conf,
            rec_px=(px, py),
            rec_text=rec_text,
            uncertainty=uncertainty,
        )
        ok, buf = cv2.imencode(".png", overlay_img)
        overlay_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

        return {
            "vision": vision_data,
            "uncertainty": uncertainty,
            "recommendation": {
                "action_type": "deploy" if action.action_type == 1 else "wait",
                "card_slot": action.card_slot,
                "card_id": rec_card,
                "x_bin": action.x_bin,
                "y_bin": action.y_bin,
                "pixel_target": [px, py] if px is not None else None,
                "text": rec_text,
                "critic_value": round(val, 3),
                "latency_ms": round(lat_ms, 2),
                "model_label": self.model_label,
                "auto_input_enabled": self.AUTO_INPUT_ENABLED,
            },
            "overlay_png_base64": overlay_b64,
        }

    def render_overlay(
        self,
        frame_bgr: np.ndarray,
        bounds: ArenaBounds,
        entities: Dict[str, list],
        elixir_val: float,
        elixir_conf: float,
        rec_px: Tuple[Optional[int], Optional[int]],
        rec_text: str,
        uncertainty: dict,
    ) -> np.ndarray:
        out = frame_bgr.copy()

        # Arena box
        cv2.rectangle(
            out,
            (bounds.x, bounds.y),
            (bounds.x + bounds.w, bounds.y + bounds.h),
            (60, 220, 140),
            2,
        )

        # Detected entities
        for ent in entities.get("friendly_entities", []):
            bx, by, bw, bh = ent["bbox_px"]
            cv2.rectangle(out, (bx, by), (bx + bw, by + bh), (255, 175, 55), 2)
        for ent in entities.get("enemy_entities", []):
            bx, by, bw, bh = ent["bbox_px"]
            cv2.rectangle(out, (bx, by), (bx + bw, by + bh), (75, 75, 255), 2)

        # Recommended deployment target
        if rec_px[0] is not None and rec_px[1] is not None:
            cv2.circle(out, (rec_px[0], rec_px[1]), 18, (0, 220, 255), 3)
            cv2.circle(out, (rec_px[0], rec_px[1]), 6, (0, 255, 180), -1)

        # Top HUD banner
        cv2.rectangle(out, (0, 0), (out.shape[1], 56), (18, 22, 32), -1)
        cv2.putText(out, rec_text, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 245, 180), 2)
        sub = f"Elixir~{elixir_val:.1f} (conf {elixir_conf:.2f}) | Arena conf {bounds.confidence:.2f} | AutoInput: OFF"
        cv2.putText(out, sub, (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 210, 230), 1)
        return out
