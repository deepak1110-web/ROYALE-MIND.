"""Non-blocking real-time AI inference worker with timeout, validation, and metrics."""

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

from config.game_config import CARD_DEFINITIONS
from config.model_config import ModelConfig
from game.state import Action, CanonicalObservation
from agent.action_mask import compute_action_masks_from_obs
from agent.actor_critic import ActorCriticAgent
from agent.checkpoint import find_best_trained_checkpoint, load_checkpoint
from agent.encoder import ObservationEncoder


logger = logging.getLogger("royale_mind.inference")


class RealTimeAIPlayer:
    """
    Executes neural-network inference asynchronously on a dedicated background thread
    so the Pygame 60 FPS loop never stalls.

    Strict honesty guarantee:
      - Uses trained checkpoint when explicitly loaded/found.
      - Otherwise clearly identifies itself as "UNTRAINED (Random Init)".
      - Never silently substitutes scripted rules in neural mode.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        decision_interval: float = 0.45,
        inference_timeout: float = 0.25,
        deterministic: bool = False,
        auto_discover_checkpoint: bool = True,
    ):
        self.decision_interval = decision_interval
        self.inference_timeout = inference_timeout
        self.deterministic = deterministic
        self.encoder = ObservationEncoder()

        self.agent: ActorCriticAgent
        self.checkpoint_label: str = "Neural AI — UNTRAINED (Random Init)"
        self.is_trained: bool = False
        self.load_error: Optional[str] = None

        resolved_ckpt: Optional[Path] = Path(checkpoint_path) if checkpoint_path else None
        if resolved_ckpt is None and auto_discover_checkpoint:
            resolved_ckpt = find_best_trained_checkpoint("checkpoints")

        if resolved_ckpt is not None and resolved_ckpt.exists():
            try:
                self.agent = load_checkpoint(resolved_ckpt)
                stage = str(self.agent.metadata.get("training_stage", "trained"))
                self.is_trained = stage != "untrained"
                self.checkpoint_label = f"Neural AI — {stage.upper()} ({resolved_ckpt.name})"
            except Exception as exc:
                logger.exception("Failed to load checkpoint %s: %s", resolved_ckpt, exc)
                self.load_error = str(exc)
                self.agent = ActorCriticAgent(ModelConfig())
                self.is_trained = False
                self.checkpoint_label = "Neural AI — UNTRAINED (Checkpoint Load Fallback)"
        else:
            self.agent = ActorCriticAgent(ModelConfig())
            self.is_trained = False
            self.checkpoint_label = "Neural AI — UNTRAINED (Random Init)"

        self._req_queue: queue.Queue[Optional[CanonicalObservation]] = queue.Queue(maxsize=1)
        self._resp_lock = threading.Lock()
        self._latest_action: Optional[Action] = None
        self._latest_info: Dict[str, object] = {
            "last_latency_ms": 0.0,
            "last_value": 0.0,
            "last_decision": "WAIT",
            "inferences": 0,
            "timeouts": 0,
            "errors": 0,
            "action_history": [],
        }
        self._last_submit_time: float = -999.0
        self._pending_since: Optional[float] = None
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._worker_loop, name="RoyaleMindAIWorker", daemon=True)
        self._worker.start()

    def switch_checkpoint(self, checkpoint_path: str | Path) -> str:
        """Safely hot-swap the active neural model from disk."""
        new_agent = load_checkpoint(checkpoint_path)
        stage = str(new_agent.metadata.get("training_stage", "trained"))
        with self._resp_lock:
            self.agent = new_agent
            self.is_trained = stage != "untrained"
            self.checkpoint_label = f"Neural AI — {stage.upper()} ({Path(checkpoint_path).name})"
            self.load_error = None
        return self.checkpoint_label

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                obs = self._req_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if obs is None:
                break

            try:
                encoded = self.encoder.encode(obs)
                masks = compute_action_masks_from_obs(obs, self.agent.config)
                with self._resp_lock:
                    active_agent = self.agent
                action, _lp, val, lat_ms = active_agent.act(
                    encoded, masks, deterministic=self.deterministic
                )
                validated = self._validate_action(obs, action, masks)

                if validated.action_type == 1:
                    cid = obs.hand_cards[validated.card_slot]
                    cname = CARD_DEFINITIONS[cid].name
                    desc = f"DEPLOY {cname} @ ({validated.x_bin},{validated.y_bin})"
                else:
                    desc = "WAIT"

                with self._resp_lock:
                    self._latest_action = validated
                    self._latest_info["last_latency_ms"] = round(lat_ms, 2)
                    self._latest_info["last_value"] = round(val, 3)
                    self._latest_info["last_decision"] = desc
                    self._latest_info["inferences"] = int(self._latest_info["inferences"]) + 1
                    hist = self._latest_info["action_history"]
                    hist.append(
                        {
                            "time": round(obs.elapsed_time, 2),
                            "decision": desc,
                            "value": round(val, 3),
                            "latency_ms": round(lat_ms, 2),
                        }
                    )
                    if len(hist) > 40:
                        del hist[0]
            except Exception as exc:
                logger.exception("AI inference worker error: %s", exc)
                with self._resp_lock:
                    self._latest_action = Action.wait()
                    self._latest_info["errors"] = int(self._latest_info["errors"]) + 1
                    self._latest_info["last_decision"] = "WAIT (Fallback)"

    @staticmethod
    def _validate_action(
        obs: CanonicalObservation,
        action: Action,
        masks: Dict[str, object],
    ) -> Action:
        """Double-check legality before handing action back to GameEngine."""
        if action.action_type == 0:
            return Action.wait()
        if not bool(masks["action_type_mask"][1]):
            return Action.wait()
        if not (0 <= action.card_slot < len(obs.hand_cards)):
            return Action.wait()
        if not bool(masks["card_mask"][action.card_slot]):
            return Action.wait()
        sp = masks["spatial_masks"][action.card_slot]
        if not (0 <= action.y_bin < sp.shape[0] and 0 <= action.x_bin < sp.shape[1]):
            return Action.wait()
        if not bool(sp[action.y_bin, action.x_bin]):
            return Action.wait()
        return action

    def maybe_request_and_poll(self, obs: CanonicalObservation, now: float) -> Action:
        """
        Non-blocking hook called by the real-time game loop.
        Returns a ready Action (or Action.wait() if still thinking / waiting for cadence).
        """
        ready_action: Optional[Action] = None
        with self._resp_lock:
            if self._latest_action is not None:
                ready_action = self._latest_action
                self._latest_action = None
                self._pending_since = None

        # Enforce inference timeout guard
        if self._pending_since is not None and (now - self._pending_since) > self.inference_timeout:
            with self._resp_lock:
                self._latest_info["timeouts"] = int(self._latest_info["timeouts"]) + 1
                self._latest_info["last_decision"] = "WAIT (Timeout Fallback)"
            self._pending_since = None
            return Action.wait()

        # Submit new observation at decision interval
        if self._pending_since is None and (now - self._last_submit_time) >= self.decision_interval:
            self._last_submit_time = now
            self._pending_since = now
            try:
                if self._req_queue.full():
                    _ = self._req_queue.get_nowait()
                self._req_queue.put_nowait(obs)
            except Exception:
                pass

        return ready_action if ready_action is not None else Action.wait()

    def predict_sync(self, obs: CanonicalObservation) -> Tuple[Action, dict]:
        """Synchronous prediction helper used in unit tests and offline analysis."""
        encoded = self.encoder.encode(obs)
        masks = compute_action_masks_from_obs(obs, self.agent.config)
        action, lp, val, lat_ms = self.agent.act(encoded, masks, deterministic=self.deterministic)
        action = self._validate_action(obs, action, masks)
        return action, {
            "log_prob": lp,
            "value": val,
            "latency_ms": lat_ms,
            "masks": masks,
        }

    def get_status(self) -> Dict[str, object]:
        with self._resp_lock:
            return {
                "label": self.checkpoint_label,
                "is_trained": self.is_trained,
                "device": str(self.agent.device),
                "load_error": self.load_error,
                "last_latency_ms": self._latest_info["last_latency_ms"],
                "last_value": self._latest_info["last_value"],
                "last_decision": self._latest_info["last_decision"],
                "inferences": self._latest_info["inferences"],
                "timeouts": self._latest_info["timeouts"],
                "errors": self._latest_info["errors"],
                "action_history": list(self._latest_info["action_history"]),
            }

    def close(self) -> None:
        self._stop_event.set()
        try:
            self._req_queue.put_nowait(None)
        except Exception:
            pass
        if self._worker.is_alive():
            self._worker.join(timeout=1.0)
