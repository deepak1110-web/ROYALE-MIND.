"""Tests for observation encoding, neural network, masking, checkpoints, PPO, and AI match."""

from pathlib import Path
import time

import numpy as np
import torch

from agent.action_mask import compute_action_masks
from agent.actor_critic import ActorCriticAgent
from agent.checkpoint import load_checkpoint, save_checkpoint
from agent.encoder import ObservationEncoder
from agent.hybrid_ai import HybridMCTSPlanner
from agent.inference import RealTimeAIPlayer
from config.model_config import ModelConfig
from config.training_config import TrainingConfig
from game.engine import GameEngine
from game.environment import RoyaleMindEnv
from game.state import Action
from training.ppo import train_ppo
from training.teacher import make_teacher


def test_encoder_and_network_forward_pass():
    engine = GameEngine()
    obs = engine.reset(seed=5)
    cfg = ModelConfig()
    encoder = ObservationEncoder(cfg)
    encoded = encoder.encode(obs)
    masks = compute_action_masks(engine, 0, cfg)

    agent = ActorCriticAgent(cfg)
    report = agent.get_architecture_report()
    assert 10_000 < report["trainable_parameters"] < 10_000_000

    action, lp, val, lat_ms = agent.act(encoded, masks)
    assert action.action_type in (0, 1)
    assert np.isfinite(lp)
    assert np.isfinite(val)
    assert lat_ms >= 0.0

    # Zero illegal actions across 100 sampled decisions
    for _ in range(100):
        a, _, _, _ = agent.act(encoded, masks, deterministic=False)
        if a.action_type == 1:
            assert masks["card_mask"][a.card_slot]
            assert masks["spatial_masks"][a.card_slot, a.y_bin, a.x_bin]


def test_checkpoint_save_and_load(tmp_path: Path):
    cfg = ModelConfig()
    agent = ActorCriticAgent(cfg)
    agent.metadata = {"training_stage": "test_stage", "win_rate": 0.75}
    ckpt_file = tmp_path / "test_ckpt.pt"
    save_checkpoint(agent, ckpt_file)

    loaded = load_checkpoint(ckpt_file)
    assert loaded.metadata["training_stage"] == "test_stage"
    assert loaded.metadata["win_rate"] == 0.75

    # Weights match exactly
    for (k1, p1), (k2, p2) in zip(agent.network.state_dict().items(), loaded.network.state_dict().items()):
        assert k1 == k2
        assert torch.allclose(p1.cpu(), p2.cpu())


def test_realtime_ai_player_and_human_vs_ai_match():
    engine = GameEngine()
    engine.reset(seed=21)
    ai = RealTimeAIPlayer(checkpoint_path=None, decision_interval=0.05, auto_discover_checkpoint=False)
    try:
        assert ai.is_trained is False
        assert "UNTRAINED" in ai.checkpoint_label

        human_proxy = make_teacher("balanced", seed=22)
        for step in range(40):
            if step % 10 == 0:
                h_act = human_proxy(engine.get_state(0), engine, 0)
                engine.apply_action(0, h_act)
            ai_act, meta = ai.predict_sync(engine.get_state(1))
            assert engine.apply_action(1, ai_act) is True
            engine.tick()
            assert meta["latency_ms"] >= 0.0

        # Also test non-blocking async poll path
        _ = ai.maybe_request_and_poll(engine.get_state(1), time.perf_counter())
        time.sleep(0.12)
        async_act = ai.maybe_request_and_poll(engine.get_state(1), time.perf_counter() + 1.0)
        assert isinstance(async_act, Action)
    finally:
        ai.close()


def test_ppo_update_step(tmp_path: Path):
    tcfg = TrainingConfig(
        rollout_steps=64,
        minibatch_size=32,
        ppo_epochs=2,
        total_ppo_updates=1,
        checkpoints_dir=str(tmp_path / "ckpts"),
        logs_dir=str(tmp_path / "logs"),
    )
    res = train_ppo(
        total_updates=1,
        init_checkpoint=None,
        use_self_play=False,
        training_config=tcfg,
    )
    assert res["total_steps"] == 64
    assert Path(res["latest_checkpoint"]).exists()
    assert len(res["history"]) == 1
    assert np.isfinite(res["history"][0]["policy_loss"])
    assert np.isfinite(res["history"][0]["value_loss"])


def test_hybrid_mcts_planner():
    engine = GameEngine()
    engine.reset(seed=101)
    planner = HybridMCTSPlanner(rollout_horizon_ticks=10, num_candidates=3)
    action, meta = planner.select_action(engine, player_id=1)
    assert action.action_type in (0, 1)
    assert len(meta["candidates"]) >= 1
    assert "opponent_model" in meta
