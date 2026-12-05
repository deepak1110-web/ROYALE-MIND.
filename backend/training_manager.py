"""Thread-safe background training manager with start/pause/resume/stop and live metrics."""

import json
from pathlib import Path
import threading
import time
from typing import Callable, Dict, List, Optional

from config.model_config import ModelConfig
from config.training_config import TrainingConfig
from training.trainer import TrainingOrchestrator


class TrainingManager:
    """Manages independent background training jobs without interfering with live gameplay."""

    def __init__(self, logs_dir: str = "logs", checkpoints_dir: str = "checkpoints"):
        self.logs_dir = Path(logs_dir)
        self.checkpoints_dir = Path(checkpoints_dir)
        self._lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._resume_event = threading.Event()
        self._resume_event.set()

        self.status: str = "idle"  # idle | running | paused | stopping | completed | error
        self.current_stage: str = "none"
        self.error_message: Optional[str] = None
        self.latest_metrics: Dict[str, object] = {}
        self.metrics_history: List[dict] = self._load_existing_metrics()
        self._listeners: List[Callable[[dict], None]] = []

    def _load_existing_metrics(self) -> List[dict]:
        hist: List[dict] = []
        p = self.logs_dir / "training_metrics.jsonl"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        hist.append(json.loads(line))
                    except Exception:
                        pass
        return hist[-300:]

    def subscribe(self, fn: Callable[[dict], None]) -> None:
        with self._lock:
            self._listeners.append(fn)

    def unsubscribe(self, fn: Callable[[dict], None]) -> None:
        with self._lock:
            if fn in self._listeners:
                self._listeners.remove(fn)

    def _notify(self, payload: dict) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for fn in listeners:
            try:
                fn(payload)
            except Exception:
                pass

    def _on_metric(self, row: dict) -> None:
        with self._lock:
            self.latest_metrics = row
            self.metrics_history.append(row)
            if len(self.metrics_history) > 500:
                self.metrics_history = self.metrics_history[-500:]
        self._notify({"type": "metrics", "status": self.status, "stage": self.current_stage, "data": row})

    def _pause_check(self) -> None:
        while not self._resume_event.is_set():
            if self._stop_event.is_set():
                break
            time.sleep(0.1)

    def start(
        self,
        stage: str = "self_play",
        demo_episodes: int = 36,
        ppo_updates: int = 20,
        eval_episodes: int = 6,
        init_checkpoint: Optional[str] = None,
    ) -> Dict[str, object]:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return {"started": False, "reason": "Training already active", "status": self.status}

            self._stop_event.clear()
            self._resume_event.set()
            self.status = "running"
            self.current_stage = stage
            self.error_message = None

            def _run() -> None:
                try:
                    tcfg = TrainingConfig(
                        demo_episodes=demo_episodes,
                        total_ppo_updates=ppo_updates,
                        eval_episodes_per_opponent=eval_episodes,
                    )
                    orch = TrainingOrchestrator(model_config=ModelConfig(), training_config=tcfg)
                    if stage == "stage1":
                        res = orch.run_stage1_random_baseline(episodes_per_opponent=eval_episodes)
                        self._on_metric({"stage": "stage1_eval", "win_rate": res["win_rate"], "avg_reward": res["avg_reward"]})
                    elif stage == "imitation":
                        orch.run_stage2_imitation(
                            demo_episodes=demo_episodes,
                            metrics_callback=self._on_metric,
                            stop_flag=self._stop_event.is_set,
                        )
                    elif stage in ("ppo", "self_play"):
                        ckpt = init_checkpoint
                        if ckpt is None:
                            imit = Path(tcfg.checkpoints_dir) / "imitation_best.pt"
                            ckpt = str(imit) if imit.exists() else None
                        orch.run_stage3_4_ppo(
                            total_updates=ppo_updates,
                            use_self_play=(stage == "self_play"),
                            init_checkpoint=ckpt,
                            metrics_callback=self._on_metric,
                            pause_check=self._pause_check,
                            stop_flag=self._stop_event.is_set,
                        )
                    elif stage == "full":
                        orch.run_stage1_random_baseline(episodes_per_opponent=max(3, eval_episodes // 2))
                        if not self._stop_event.is_set():
                            orch.run_stage2_imitation(
                                demo_episodes=demo_episodes,
                                metrics_callback=self._on_metric,
                                stop_flag=self._stop_event.is_set,
                            )
                        if not self._stop_event.is_set():
                            orch.run_stage3_4_ppo(
                                total_updates=ppo_updates,
                                use_self_play=True,
                                init_checkpoint=str(Path(tcfg.checkpoints_dir) / "imitation_best.pt"),
                                metrics_callback=self._on_metric,
                                pause_check=self._pause_check,
                                stop_flag=self._stop_event.is_set,
                            )
                        if not self._stop_event.is_set():
                            best = Path(tcfg.checkpoints_dir) / "ppo_best.pt"
                            if not best.exists():
                                best = Path(tcfg.checkpoints_dir) / "ppo_latest.pt"
                            orch.run_stage5_evaluation(checkpoint_path=best, episodes_per_opponent=eval_episodes)

                    with self._lock:
                        self.status = "stopped" if self._stop_event.is_set() else "completed"
                except Exception as exc:
                    with self._lock:
                        self.status = "error"
                        self.error_message = str(exc)
                finally:
                    self._notify({"type": "status", "status": self.status, "stage": self.current_stage, "error": self.error_message})

            self._worker = threading.Thread(target=_run, name="TrainingManagerWorker", daemon=True)
            self._worker.start()

        return {"started": True, "status": self.status, "stage": stage}

    def pause(self) -> dict:
        with self._lock:
            if self.status == "running":
                self._resume_event.clear()
                self.status = "paused"
        self._notify({"type": "status", "status": self.status, "stage": self.current_stage})
        return self.get_status()

    def resume(self) -> dict:
        with self._lock:
            if self.status == "paused":
                self._resume_event.set()
                self.status = "running"
        self._notify({"type": "status", "status": self.status, "stage": self.current_stage})
        return self.get_status()

    def stop(self) -> dict:
        with self._lock:
            self._stop_event.set()
            self._resume_event.set()
            if self.status in ("running", "paused"):
                self.status = "stopping"
        self._notify({"type": "status", "status": self.status, "stage": self.current_stage})
        return self.get_status()

    def get_status(self) -> dict:
        with self._lock:
            return {
                "status": self.status,
                "stage": self.current_stage,
                "error": self.error_message,
                "latest_metrics": dict(self.latest_metrics),
                "history": list(self.metrics_history[-120:]),
            }
