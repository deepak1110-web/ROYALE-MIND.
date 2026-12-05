"""Stage 2: Generate labeled teacher-demonstration datasets from headless matches."""

import json
from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from config.model_config import ModelConfig
from config.training_config import TrainingConfig
from agent.action_mask import compute_action_masks_from_obs
from agent.encoder import ObservationEncoder
from game.engine import GameEngine
from game.state import Action
from training.teacher import make_teacher


STRATEGIES: Tuple[str, ...] = ("balanced", "defensive", "offensive", "resource")


def _compute_step_reward(
    prev_enemy_hp: float,
    prev_friendly_hp: float,
    prev_crowns: int,
    prev_enemy_crowns: int,
    obs,
    player_id: int,
) -> float:
    e_dmg = max(0.0, prev_enemy_hp - obs.enemy_tower_hp_total)
    f_dmg = max(0.0, prev_friendly_hp - obs.friendly_tower_hp_total)
    c_diff = (obs.crowns - prev_crowns) - (obs.enemy_crowns - prev_enemy_crowns)
    r = (e_dmg - f_dmg) / 700.0 + 1.5 * float(c_diff)
    if obs.done:
        if obs.winner == player_id:
            r += 4.0
        elif obs.winner == (1 - player_id):
            r -= 4.0
    return float(r)


def generate_demonstrations(
    num_episodes: int = 48,
    output_path: str | Path = "datasets/teacher_demos.npz",
    seed: int = 42,
    keep_wait_prob: float = 0.25,
    decision_ticks: int = 10,
    model_config: Optional[ModelConfig] = None,
    progress_callback=None,
) -> Dict[str, object]:
    """
    Simulate teacher-vs-teacher matches and record winning/strong teacher transitions.

    Clearly tags all generated transitions as teacher-generated demonstrations.
    """
    cfg = model_config or ModelConfig()
    encoder = ObservationEncoder(cfg)
    engine = GameEngine(x_bins=cfg.x_bins, y_bins=cfg.y_bins)
    rng = random.Random(seed)

    grids: List[np.ndarray] = []
    structs: List[np.ndarray] = []
    card_ids_list: List[np.ndarray] = []
    type_masks: List[np.ndarray] = []
    card_masks: List[np.ndarray] = []
    spatial_masks: List[np.ndarray] = []
    actions_list: List[np.ndarray] = []
    returns_list: List[float] = []

    deploy_count = 0
    wait_count = 0
    strategy_wins: Dict[str, int] = {s: 0 for s in STRATEGIES}

    for ep in range(num_episodes):
        ep_seed = seed + ep * 37
        s0 = STRATEGIES[ep % len(STRATEGIES)]
        s1 = STRATEGIES[(ep + 1 + (ep // len(STRATEGIES))) % len(STRATEGIES)]
        t0 = make_teacher(s0, seed=ep_seed + 1, model_config=cfg)
        t1 = make_teacher(s1, seed=ep_seed + 2, model_config=cfg)

        engine.reset(seed=ep_seed)

        # Record trajectories for both players, then keep the winner's trajectory (or both on draw)
        traj = {0: [], 1: []}
        prev_hp = {
            0: (engine.get_state(0).enemy_tower_hp_total, engine.get_state(0).friendly_tower_hp_total, 0, 0),
            1: (engine.get_state(1).enemy_tower_hp_total, engine.get_state(1).friendly_tower_hp_total, 0, 0),
        }

        while not engine.state.done:
            obs0 = engine.get_state(0)
            obs1 = engine.get_state(1)
            act0 = t0(obs0, engine, 0)
            act1 = t1(obs1, engine, 1)

            for pid, obs, act in ((0, obs0, act0), (1, obs1, act1)):
                encoded = encoder.encode(obs)
                masks = compute_action_masks_from_obs(obs, cfg)
                traj[pid].append((encoded, masks, act))

            engine.apply_action(0, act0)
            engine.apply_action(1, act1)
            for _ in range(decision_ticks):
                if engine.state.done:
                    break
                engine.tick()

            for pid in (0, 1):
                after = engine.get_state(pid)
                pe, pf, pc, pec = prev_hp[pid]
                rew = _compute_step_reward(pe, pf, pc, pec, after, pid)
                prev_hp[pid] = (after.enemy_tower_hp_total, after.friendly_tower_hp_total, after.crowns, after.enemy_crowns)
                if traj[pid]:
                    enc, msk, act = traj[pid][-1]
                    traj[pid][-1] = (enc, msk, act, rew)

        winner = engine.state.winner
        if winner == 0:
            strategy_wins[s0] += 1
            chosen_pids = [0]
        elif winner == 1:
            strategy_wins[s1] += 1
            chosen_pids = [1]
        else:
            chosen_pids = [0, 1]

        gamma = 0.99
        for pid in chosen_pids:
            # Compute discounted returns-to-go
            ep_traj = traj[pid]
            rets = np.zeros(len(ep_traj), dtype=np.float32)
            running = 0.0
            for idx in range(len(ep_traj) - 1, -1, -1):
                item = ep_traj[idx]
                rew = float(item[3]) if len(item) > 3 else 0.0
                running = rew + gamma * running
                rets[idx] = running

            for idx, item in enumerate(ep_traj):
                enc, msk, act = item[0], item[1], item[2]
                is_deploy = act.action_type == 1
                if not is_deploy and rng.random() > keep_wait_prob:
                    continue
                if is_deploy:
                    deploy_count += 1
                else:
                    wait_count += 1

                grids.append(enc["grid"])
                structs.append(enc["structured"])
                card_ids_list.append(enc["card_ids"])
                type_masks.append(msk["action_type_mask"])
                card_masks.append(msk["card_mask"])
                spatial_masks.append(msk["spatial_masks"])
                actions_list.append(
                    np.array([act.action_type, act.card_slot, act.x_bin, act.y_bin], dtype=np.int64)
                )
                returns_list.append(float(rets[idx]))

        if progress_callback is not None:
            progress_callback(ep + 1, num_episodes)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_file,
        grid=np.asarray(grids, dtype=np.float32),
        structured=np.asarray(structs, dtype=np.float32),
        card_ids=np.asarray(card_ids_list, dtype=np.int64),
        action_type_mask=np.asarray(type_masks, dtype=bool),
        card_mask=np.asarray(card_masks, dtype=bool),
        spatial_masks=np.asarray(spatial_masks, dtype=bool),
        actions=np.asarray(actions_list, dtype=np.int64),
        returns=np.asarray(returns_list, dtype=np.float32),
    )

    summary = {
        "source": "teacher_demonstrations",
        "dataset_path": str(out_file),
        "episodes": num_episodes,
        "total_samples": len(actions_list),
        "deploy_samples": deploy_count,
        "wait_samples": wait_count,
        "strategy_wins": strategy_wins,
    }
    meta_file = out_file.with_suffix(".json")
    meta_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
