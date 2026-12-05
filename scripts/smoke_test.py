"""Quick end-to-end smoke test verifying ROYALE-MIND engine, CUDA/CPU, network, AI, and vision."""

from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from agent.actor_critic import ActorCriticAgent
from agent.checkpoint import find_best_trained_checkpoint
from agent.inference import RealTimeAIPlayer
from config.model_config import get_device_info
from game.engine import GameEngine
from training.teacher import make_teacher
from vision.detector import ClashVisionPipeline


def main() -> None:
    print("=== ROYALE-MIND SMOKE TEST ===")
    hw = get_device_info()
    print(f"Hardware: PyTorch {hw['torch_version']} | Device={hw['selected_device']} | GPU={hw['gpu_name']}")

    agent = ActorCriticAgent()
    arch = agent.get_architecture_report()
    print(f"Model: {arch['trainable_parameters']:,} trainable params ({arch['model_size_mb']} MB)")

    engine = GameEngine()
    engine.reset(seed=42)
    teacher = make_teacher("balanced", seed=42)

    best_ckpt = find_best_trained_checkpoint("checkpoints")
    ai = RealTimeAIPlayer(checkpoint_path=best_ckpt, decision_interval=0.1, auto_discover_checkpoint=True)
    print(f"AI Opponent: {ai.checkpoint_label}")

    t0 = time.perf_counter()
    ticks = 0
    while not engine.state.done and ticks < 1200:
        if ticks % 10 == 0:
            engine.apply_action(0, teacher(engine.get_state(0), engine, 0))
            ai_act, _ = ai.predict_sync(engine.get_state(1))
            engine.apply_action(1, ai_act)
        engine.tick()
        ticks += 1
    elapsed = time.perf_counter() - t0
    ai.close()
    print(f"Simulated {ticks} ticks ({engine.state.elapsed_time:.1f}s match) in {elapsed:.3f}s ({ticks / elapsed:.0f} ticks/s)")
    print(f"Crowns Blue {engine.state.players[0].crowns} : {engine.state.players[1].crowns} Red")

    # Vision smoke check
    dummy_img = np.zeros((480, 270, 3), dtype=np.uint8)
    dummy_img[20:380, 15:255] = (50, 120, 55)
    pipe = ClashVisionPipeline(checkpoint_path=best_ckpt)
    vis = pipe.analyze_frame(dummy_img)
    print(f"Vision Smoke: {vis['recommendation']['text']} | AutoInput={vis['recommendation']['auto_input_enabled']}")
    print("=== SMOKE TEST PASSED ===")


if __name__ == "__main__":
    main()
