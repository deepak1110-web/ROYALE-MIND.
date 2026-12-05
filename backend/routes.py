"""REST API routes for system status, training control, checkpoints, evaluation, battle, and vision."""

from dataclasses import asdict
import json
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from agent.actor_critic import ActorCriticAgent
from agent.checkpoint import find_best_trained_checkpoint, list_checkpoints, validate_checkpoint_file
from backend.battle_session import LiveBattleSession
from backend.training_manager import TrainingManager
from config.game_config import CARD_DEFINITIONS
from config.model_config import ModelConfig, get_device_info
from training.evaluate import evaluate_policy
from vision.capture_pc import PCScreenCapture
from vision.detector import ClashVisionPipeline


router = APIRouter(prefix="/api")

# Shared singletons imported by websocket.py as well
training_manager = TrainingManager()
battle_session = LiveBattleSession()
_vision_pipeline: Optional[ClashVisionPipeline] = None


def get_vision_pipeline() -> ClashVisionPipeline:
    global _vision_pipeline
    if _vision_pipeline is None:
        _vision_pipeline = ClashVisionPipeline()
    return _vision_pipeline


class TrainStartRequest(BaseModel):
    stage: str = "self_play"  # stage1 | imitation | ppo | self_play | full
    demo_episodes: int = 36
    ppo_updates: int = 20
    eval_episodes: int = 6
    init_checkpoint: Optional[str] = None


class EvalRequest(BaseModel):
    checkpoint_path: Optional[str] = None
    episodes_per_opponent: int = 5


class BattleStartRequest(BaseModel):
    mode: str = "neural"  # neural | baseline | ai_vs_ai
    strategy: str = "balanced"
    checkpoint_path: Optional[str] = None
    seed: Optional[int] = None


class BattleActionRequest(BaseModel):
    card_slot: int
    world_x: float
    world_y: float


class BattleSpeedRequest(BaseModel):
    speed: float = 1.0


@router.get("/health")
def health() -> dict:
    agent = ActorCriticAgent(ModelConfig())
    best = find_best_trained_checkpoint("checkpoints")
    return {
        "status": "ok",
        "hardware": get_device_info(),
        "architecture": agent.get_architecture_report(),
        "best_checkpoint": str(best) if best else None,
        "training_status": training_manager.status,
    }


@router.get("/cards")
def get_cards() -> dict:
    return {"cards": [asdict(c) for c in CARD_DEFINITIONS.values()]}


@router.get("/checkpoints")
def get_checkpoints() -> dict:
    return {"checkpoints": list_checkpoints("checkpoints")}


@router.post("/checkpoints/validate")
def validate_checkpoint(path: str) -> dict:
    try:
        return validate_checkpoint_file(path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/training/status")
def get_training_status() -> dict:
    return training_manager.get_status()


@router.post("/training/start")
def start_training(req: TrainStartRequest) -> dict:
    return training_manager.start(
        stage=req.stage,
        demo_episodes=req.demo_episodes,
        ppo_updates=req.ppo_updates,
        eval_episodes=req.eval_episodes,
        init_checkpoint=req.init_checkpoint,
    )


@router.post("/training/pause")
def pause_training() -> dict:
    return training_manager.pause()


@router.post("/training/resume")
def resume_training() -> dict:
    return training_manager.resume()


@router.post("/training/stop")
def stop_training() -> dict:
    return training_manager.stop()


@router.get("/evaluation/reports")
def get_evaluation_reports() -> dict:
    logs_dir = Path("logs")
    reports = {}
    for name in ("stage1_random_eval.json", "stage2_imitation_eval.json", "stage5_final_eval.json", "full_pipeline_summary.json"):
        p = logs_dir / name
        if p.exists():
            try:
                reports[name] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    return {"reports": reports}


@router.post("/evaluation/run")
def run_evaluation(req: EvalRequest) -> dict:
    ckpt = req.checkpoint_path
    if ckpt is None:
        best = find_best_trained_checkpoint("checkpoints")
        ckpt = str(best) if best else None
    report = evaluate_policy(
        checkpoint_path=ckpt,
        opponents=["random", "defensive", "offensive", "balanced", "resource"],
        episodes_per_opponent=req.episodes_per_opponent,
        save_report_path="logs/stage5_final_eval.json",
    )
    return report


@router.post("/battle/start")
def start_battle(req: BattleStartRequest) -> dict:
    return battle_session.start(
        mode=req.mode,
        strategy=req.strategy,
        checkpoint_path=req.checkpoint_path,
        seed=req.seed,
    )


@router.post("/battle/action")
def send_battle_action(req: BattleActionRequest) -> dict:
    return battle_session.apply_human_action(req.card_slot, req.world_x, req.world_y)


@router.post("/battle/stop")
def stop_battle() -> dict:
    battle_session.stop()
    return {"stopped": True}


@router.post("/battle/pause")
def pause_battle() -> dict:
    return battle_session.pause()


@router.post("/battle/resume")
def resume_battle() -> dict:
    return battle_session.resume()


@router.post("/battle/speed")
def set_battle_speed(req: BattleSpeedRequest) -> dict:
    return battle_session.set_speed(req.speed)


@router.get("/battle/state")
def get_battle_state() -> dict:
    return battle_session.serialize_state()


@router.get("/history")
def get_battle_history(limit: int = 50) -> dict:
    return {"matches": battle_session.db.list_history(limit=limit)}


@router.get("/analytics")
def get_battle_analytics() -> dict:
    return battle_session.db.get_analytics()


@router.post("/vision/analyze-upload")
async def analyze_uploaded_screenshot(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    frame, err = PCScreenCapture.decode_bytes(raw)
    if err or frame is None:
        raise HTTPException(status_code=400, detail=err or "Invalid image")
    pipe = get_vision_pipeline()
    return pipe.analyze_frame(frame)


@router.post("/vision/capture-pc")
def analyze_pc_capture() -> dict:
    pipe = get_vision_pipeline()
    frame, err = pipe.pc_cap.capture()
    if err or frame is None:
        raise HTTPException(status_code=500, detail=err or "Screen capture failed")
    return pipe.analyze_frame(frame)


@router.post("/vision/capture-android")
def analyze_android_capture() -> dict:
    pipe = get_vision_pipeline()
    frame, err = pipe.android_cap.capture()
    if err or frame is None:
        raise HTTPException(status_code=400, detail=err or "ADB capture failed")
    return pipe.analyze_frame(frame)
