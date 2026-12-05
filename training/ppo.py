"""Stage 3 & 4: PPO Reinforcement Learning + Self-Play trainer in PyTorch."""

from collections import deque
import json
from pathlib import Path
import time
from typing import Callable, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from config.model_config import ModelConfig
from config.training_config import TrainingConfig
from agent.actor_critic import ActorCriticAgent
from agent.checkpoint import load_checkpoint, save_checkpoint
from game.environment import RoyaleMindEnv
from training.rollout import RolloutBuffer
from training.self_play import SelfPlayPool
from training.teacher import make_teacher


def _try_create_tb_writer(log_dir: Path):
    try:
        from torch.utils.tensorboard import SummaryWriter

        tb_dir = log_dir / "tensorboard"
        tb_dir.mkdir(parents=True, exist_ok=True)
        return SummaryWriter(log_dir=str(tb_dir))
    except Exception:
        return None


def train_ppo(
    total_updates: Optional[int] = None,
    init_checkpoint: Optional[str | Path] = "checkpoints/imitation_best.pt",
    use_self_play: bool = True,
    training_config: Optional[TrainingConfig] = None,
    model_config: Optional[ModelConfig] = None,
    device: Optional[str] = None,
    metrics_callback: Optional[Callable[[dict], None]] = None,
    pause_check: Optional[Callable[[], None]] = None,
    stop_flag: Optional[Callable[[], bool]] = None,
) -> Dict[str, object]:
    """
    Run genuine PPO reinforcement learning (with optional self-play opponent pool).

    Saves `checkpoints/ppo_latest.pt`, `checkpoints/ppo_best.pt`, and `checkpoints/self_play_latest.pt`.
    """
    tcfg = training_config or TrainingConfig()
    mcfg = model_config or ModelConfig()
    updates = total_updates if total_updates is not None else tcfg.total_ppo_updates

    # Initialize policy: either from imitation checkpoint or fresh random weights
    if init_checkpoint is not None and Path(init_checkpoint).exists():
        agent = load_checkpoint(init_checkpoint, device=device)
        start_stage = "ppo_from_imitation"
    else:
        agent = ActorCriticAgent(model_config=mcfg, device=device)
        start_stage = "ppo_from_scratch"

    net = agent.network
    optimizer = torch.optim.Adam(net.parameters(), lr=tcfg.learning_rate, eps=1e-5)

    env = RoyaleMindEnv(model_config=mcfg, training_config=tcfg)
    pool = SelfPlayPool(
        pool_dir=Path(tcfg.checkpoints_dir) / "pool",
        model_config=mcfg,
        training_config=tcfg,
        seed=tcfg.seed,
    )

    buffer = RolloutBuffer(tcfg.rollout_steps, mcfg)
    np_rng = np.random.default_rng(tcfg.seed)

    log_dir = Path(tcfg.logs_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = log_dir / "training_metrics.jsonl"
    tb_writer = _try_create_tb_writer(log_dir)

    ckpt_dir = Path(tcfg.checkpoints_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Set initial opponent
    def _pick_opponent(ep_idx: int) -> str:
        if use_self_play:
            opp_name, opp_fn = pool.sample_opponent(agent)
            env.set_opponent(opp_fn)
            return opp_name
        strat = ("balanced", "defensive", "offensive", "resource")[ep_idx % 4]
        env.set_opponent(make_teacher(strat, seed=tcfg.seed + ep_idx, model_config=mcfg))
        return f"baseline:{strat}"

    ep_counter = 0
    total_steps = 0
    best_win_rate = -1.0
    best_avg_reward = -1e9
    recent_rewards: deque = deque(maxlen=40)
    recent_wins: deque = deque(maxlen=40)
    recent_durations: deque = deque(maxlen=40)
    history = []

    _pick_opponent(ep_counter)
    obs, info = env.reset(seed=tcfg.seed + ep_counter)
    ep_reward = 0.0

    for update in range(1, updates + 1):
        if stop_flag is not None and stop_flag():
            break
        if pause_check is not None:
            pause_check()

        t_start = time.perf_counter()
        buffer.reset()
        net.eval()

        # 1. Collect rollout
        for _step in range(tcfg.rollout_steps):
            masks = info["masks"]
            action, log_prob, value, _lat = agent.act(obs, masks, deterministic=False)
            act_arr = np.array(
                [action.action_type, action.card_slot, action.x_bin, action.y_bin],
                dtype=np.int64,
            )

            next_obs, reward, terminated, truncated, next_info = env.step(act_arr)
            done = terminated or truncated
            buffer.add(obs, masks, act_arr, log_prob, value, reward, done)

            ep_reward += reward
            total_steps += 1
            obs = next_obs
            info = next_info

            if done:
                recent_rewards.append(ep_reward)
                recent_wins.append(1.0 if next_info.get("winner") == 0 else 0.0)
                recent_durations.append(float(next_info.get("elapsed_time", 0.0)))
                ep_counter += 1
                ep_reward = 0.0
                _pick_opponent(ep_counter)
                obs, info = env.reset(seed=tcfg.seed + ep_counter * 17)

        # Bootstrap last value
        with torch.no_grad():
            tensors = agent._obs_to_tensors(obs, info["masks"])
            last_val = float(net.forward_value(tensors[0], tensors[1], tensors[2])[0].item())
        buffer.compute_gae(last_val, gamma=tcfg.gamma, gae_lambda=tcfg.gae_lambda)

        # 2. PPO optimization epochs
        net.train()
        pg_losses, val_losses, entropies, kls = [], [], [], []
        for _epoch in range(tcfg.ppo_epochs):
            early_stop_kl = False
            for mb in buffer.iterate_minibatches(tcfg.minibatch_size, agent.device, np_rng):
                (
                    b_grid,
                    b_struct,
                    b_cids,
                    b_tmask,
                    b_cmask,
                    b_spmask,
                    b_actions,
                    b_old_lp,
                    b_adv,
                    b_ret,
                    _b_old_val,
                ) = mb

                out = net.forward_policy_and_value(
                    b_grid, b_struct, b_cids, b_tmask, b_cmask, b_spmask, actions=b_actions
                )
                new_lp = out["log_prob"]
                entropy = out["entropy"].mean()
                new_val = out["value"]

                log_ratio = new_lp - b_old_lp
                ratio = torch.exp(log_ratio)
                approx_kl = float((b_old_lp - new_lp).mean().item())

                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1.0 - tcfg.ppo_clip, 1.0 + tcfg.ppo_clip) * b_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * F.mse_loss(new_val, b_ret)
                loss = policy_loss + tcfg.value_coef * value_loss - tcfg.entropy_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), tcfg.max_grad_norm)
                optimizer.step()

                pg_losses.append(float(policy_loss.item()))
                val_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))
                kls.append(approx_kl)

                if tcfg.target_kl > 0 and approx_kl > tcfg.target_kl * 2.5:
                    early_stop_kl = True
                    break
            if early_stop_kl:
                break

        elapsed = time.perf_counter() - t_start
        win_rate = float(np.mean(recent_wins)) if recent_wins else 0.0
        avg_rew = float(np.mean(recent_rewards)) if recent_rewards else 0.0
        avg_dur = float(np.mean(recent_durations)) if recent_durations else 0.0

        stage_tag = "ppo_self_play" if use_self_play else "ppo"
        agent.metadata = {
            "training_stage": stage_tag,
            "init_source": start_stage,
            "ppo_updates": update,
            "total_steps": total_steps,
            "episodes_completed": ep_counter,
            "win_rate": round(win_rate, 4),
            "avg_reward": round(avg_rew, 4),
        }

        latest_name = "self_play_latest.pt" if use_self_play else "ppo_latest.pt"
        save_checkpoint(agent, ckpt_dir / latest_name)
        save_checkpoint(agent, ckpt_dir / "ppo_latest.pt")

        if use_self_play and (update % tcfg.self_play_snapshot_interval == 0):
            pool.register_snapshot(agent, f"ppo_upd_{update:04d}")

        if len(recent_wins) >= 3 and (win_rate > best_win_rate or (win_rate == best_win_rate and avg_rew > best_avg_reward)):
            best_win_rate = win_rate
            best_avg_reward = avg_rew
            save_checkpoint(agent, ckpt_dir / "ppo_best.pt")

        row = {
            "stage": stage_tag,
            "update": update,
            "total_updates": updates,
            "total_steps": total_steps,
            "episodes": ep_counter,
            "win_rate": round(win_rate, 4),
            "avg_reward": round(avg_rew, 4),
            "avg_duration": round(avg_dur, 2),
            "policy_loss": round(float(np.mean(pg_losses)) if pg_losses else 0.0, 5),
            "value_loss": round(float(np.mean(val_losses)) if val_losses else 0.0, 5),
            "entropy": round(float(np.mean(entropies)) if entropies else 0.0, 4),
            "approx_kl": round(float(np.mean(kls)) if kls else 0.0, 5),
            "sps": round(tcfg.rollout_steps / max(1e-4, elapsed), 1),
            "device": str(agent.device),
        }
        history.append(row)
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        if tb_writer is not None:
            tb_writer.add_scalar("train/win_rate", row["win_rate"], total_steps)
            tb_writer.add_scalar("train/avg_reward", row["avg_reward"], total_steps)
            tb_writer.add_scalar("train/policy_loss", row["policy_loss"], total_steps)
            tb_writer.add_scalar("train/value_loss", row["value_loss"], total_steps)
            tb_writer.add_scalar("train/entropy", row["entropy"], total_steps)
            tb_writer.add_scalar("train/sps", row["sps"], total_steps)

        if metrics_callback is not None:
            metrics_callback(row)

    if tb_writer is not None:
        tb_writer.close()

    return {
        "stage": "ppo_self_play" if use_self_play else "ppo",
        "total_steps": total_steps,
        "episodes": ep_counter,
        "best_win_rate": round(best_win_rate, 4),
        "best_avg_reward": round(best_avg_reward, 4),
        "latest_checkpoint": str(ckpt_dir / "ppo_latest.pt"),
        "best_checkpoint": str(ckpt_dir / "ppo_best.pt"),
        "history": history,
    }
