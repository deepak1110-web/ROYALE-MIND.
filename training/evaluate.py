"""Stage 1 & Stage 5: Controlled held-out evaluation suite & analytics."""

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from config.game_config import CARD_IDS
from config.model_config import ModelConfig
from config.training_config import TrainingConfig
from agent.action_mask import compute_action_masks_from_obs
from agent.actor_critic import ActorCriticAgent
from agent.checkpoint import load_checkpoint
from agent.encoder import ObservationEncoder
from game.environment import RoyaleMindEnv
from game.state import Action
from training.self_play import NeuralOpponentWrapper
from training.teacher import make_teacher


def evaluate_policy(
    agent: Optional[ActorCriticAgent] = None,
    checkpoint_path: Optional[str | Path] = None,
    opponents: Optional[List[str]] = None,
    episodes_per_opponent: int = 8,
    seed_base: int = 90000,
    deterministic: bool = False,
    model_config: Optional[ModelConfig] = None,
    training_config: Optional[TrainingConfig] = None,
    save_report_path: Optional[str | Path] = None,
) -> Dict[str, object]:
    """
    Evaluate an ActorCriticAgent (or fresh random agent) on held-out seeds against multiple baselines.

    Tracks wins, losses, draws, rewards, tower damage, elixir efficiency, invalid actions,
    match duration, card usage distribution, and spatial deployment heatmap.
    """
    mcfg = model_config or ModelConfig()
    tcfg = training_config or TrainingConfig()

    if agent is None:
        if checkpoint_path is not None and Path(checkpoint_path).exists():
            agent = load_checkpoint(checkpoint_path)
        else:
            agent = ActorCriticAgent(model_config=mcfg)

    opp_names = opponents or ["random", "defensive", "offensive", "balanced", "resource"]
    env = RoyaleMindEnv(model_config=mcfg, training_config=tcfg)

    overall_wins = 0
    overall_losses = 0
    overall_draws = 0
    overall_rewards: List[float] = []
    overall_dmg_dealt: List[float] = []
    overall_dmg_taken: List[float] = []
    overall_elixir_spent: List[float] = []
    overall_elixir_wasted: List[float] = []
    overall_durations: List[float] = []
    total_decisions = 0
    total_invalid = 0

    card_usage: Dict[str, int] = {cid: 0 for cid in CARD_IDS}
    deploy_heatmap = np.zeros((mcfg.y_bins, mcfg.x_bins), dtype=np.int64)
    per_opponent: Dict[str, dict] = {}

    for opp_idx, opp_name in enumerate(opp_names):
        wins = 0
        losses = 0
        draws = 0
        rewards: List[float] = []
        dmg_dealt: List[float] = []
        dmg_taken: List[float] = []
        elx_spent: List[float] = []
        elx_wasted: List[float] = []
        durations: List[float] = []
        opp_invalid = 0
        opp_decisions = 0

        for ep in range(episodes_per_opponent):
            ep_seed = seed_base + opp_idx * 1000 + ep
            if Path(opp_name).exists():
                opp_agent = load_checkpoint(opp_name, device=str(agent.device))
                opp_fn = NeuralOpponentWrapper(opp_agent, f"Checkpoint ({Path(opp_name).name})")
            else:
                opp_fn = make_teacher(opp_name, seed=ep_seed + 77, model_config=mcfg)

            env.set_opponent(opp_fn)
            obs, info = env.reset(seed=ep_seed)
            done = False
            ep_reward = 0.0

            while not done:
                action, _lp, _val, _lat = agent.act(obs, info["masks"], deterministic=deterministic)
                act_arr = np.array([action.action_type, action.card_slot, action.x_bin, action.y_bin], dtype=np.int64)
                opp_decisions += 1
                total_decisions += 1
                if action.action_type == 1:
                    raw = info["raw_state"]
                    cid = raw.hand_cards[action.card_slot]
                    card_usage[cid] = card_usage.get(cid, 0) + 1
                    deploy_heatmap[action.y_bin, action.x_bin] += 1

                obs, reward, terminated, truncated, info = env.step(act_arr)
                ep_reward += reward
                done = terminated or truncated

            winner = info.get("winner")
            if winner == 0:
                wins += 1
                overall_wins += 1
            elif winner == 1:
                losses += 1
                overall_losses += 1
            else:
                draws += 1
                overall_draws += 1

            rewards.append(ep_reward)
            overall_rewards.append(ep_reward)

            p0 = env.engine.state.players[0]
            p1 = env.engine.state.players[1]
            dmg_dealt.append(p0.tower_damage_dealt)
            dmg_taken.append(p1.tower_damage_dealt)
            elx_spent.append(p0.elixir_spent)
            elx_wasted.append(p0.elixir_wasted)
            durations.append(float(info.get("elapsed_time", 0.0)))

            overall_dmg_dealt.append(p0.tower_damage_dealt)
            overall_dmg_taken.append(p1.tower_damage_dealt)
            overall_elixir_spent.append(p0.elixir_spent)
            overall_elixir_wasted.append(p0.elixir_wasted)
            overall_durations.append(float(info.get("elapsed_time", 0.0)))
            opp_invalid += p0.invalid_actions
            total_invalid += p0.invalid_actions

        n_ep = max(1, episodes_per_opponent)
        avg_sp = float(np.mean(elx_spent)) if elx_spent else 0.0
        avg_dd = float(np.mean(dmg_dealt)) if dmg_dealt else 0.0
        per_opponent[opp_name] = {
            "episodes": episodes_per_opponent,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "win_rate": round(wins / n_ep, 4),
            "avg_reward": round(float(np.mean(rewards)), 4),
            "avg_tower_damage_dealt": round(avg_dd, 1),
            "avg_tower_damage_taken": round(float(np.mean(dmg_taken)), 1),
            "elixir_efficiency": round(avg_dd / max(1.0, avg_sp), 2),
            "avg_elixir_wasted": round(float(np.mean(elx_wasted)), 2),
            "invalid_action_pct": round((opp_invalid / max(1, opp_decisions)) * 100.0, 3),
            "avg_match_duration": round(float(np.mean(durations)), 2),
        }

    total_matches = max(1, overall_wins + overall_losses + overall_draws)
    avg_overall_sp = float(np.mean(overall_elixir_spent)) if overall_elixir_spent else 0.0
    avg_overall_dd = float(np.mean(overall_dmg_dealt)) if overall_dmg_dealt else 0.0

    report = {
        "agent_metadata": dict(agent.metadata),
        "device": str(agent.device),
        "total_matches": total_matches,
        "wins": overall_wins,
        "losses": overall_losses,
        "draws": overall_draws,
        "win_rate": round(overall_wins / total_matches, 4),
        "avg_reward": round(float(np.mean(overall_rewards)) if overall_rewards else 0.0, 4),
        "avg_tower_damage_dealt": round(avg_overall_dd, 1),
        "avg_tower_damage_taken": round(float(np.mean(overall_dmg_taken)) if overall_dmg_taken else 0.0, 1),
        "elixir_efficiency": round(avg_overall_dd / max(1.0, avg_overall_sp), 2),
        "avg_elixir_wasted": round(float(np.mean(overall_elixir_wasted)) if overall_elixir_wasted else 0.0, 2),
        "invalid_action_pct": round((total_invalid / max(1, total_decisions)) * 100.0, 3),
        "avg_match_duration": round(float(np.mean(overall_durations)) if overall_durations else 0.0, 2),
        "per_opponent": per_opponent,
        "card_usage": card_usage,
        "deployment_heatmap": deploy_heatmap.tolist(),
    }

    if save_report_path is not None:
        out = Path(save_report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
