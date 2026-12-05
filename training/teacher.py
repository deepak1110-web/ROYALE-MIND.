"""Transparent rule-based teacher & baseline opponent policies.

NOTE: These are explicit scripted baselines used ONLY for:
  1. Stage 1 & Stage 5 benchmarking baselines (clearly labeled "Scripted Baseline").
  2. Stage 2 Imitation Learning demonstration generation (clearly labeled teacher-generated).
  3. Playable "Human vs Scripted Baseline" mode.
They are NEVER substituted inside Neural AI mode.
"""

import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from config.game_config import ARENA_HEIGHT, ARENA_WIDTH, CARD_DEFINITIONS
from config.model_config import ModelConfig
from agent.action_mask import compute_action_masks_from_obs
from game.state import Action, CanonicalObservation


def _coord_to_bin(cx: float, cy: float, cfg: ModelConfig) -> Tuple[int, int]:
    xb = int(np.clip(cx / (ARENA_WIDTH / cfg.x_bins), 0, cfg.x_bins - 1))
    yb = int(np.clip(cy / (ARENA_HEIGHT / cfg.y_bins), 0, cfg.y_bins - 1))
    return xb, yb


def _snap_to_legal_bin(
    spatial_mask: np.ndarray,
    desired_x: int,
    desired_y: int,
) -> Tuple[int, int]:
    """Find the closest legal (x_bin, y_bin) to the desired coordinates."""
    if spatial_mask[desired_y, desired_x]:
        return desired_x, desired_y
    ys, xs = np.where(spatial_mask)
    if len(ys) == 0:
        return 0, 0
    dists = (xs - desired_x) ** 2 + (ys - desired_y) ** 2
    idx = int(np.argmin(dists))
    return int(xs[idx]), int(ys[idx])


class RandomLegalPolicy:
    """Uniform random policy over strictly legal masked actions."""

    def __init__(self, seed: int = 123, deploy_prob: float = 0.45, model_config: Optional[ModelConfig] = None):
        self.rng = random.Random(seed)
        self.deploy_prob = deploy_prob
        self.config = model_config or ModelConfig()
        self.label = "Random Legal Policy"

    def __call__(self, obs: CanonicalObservation, engine=None, player_id: int = 1) -> Action:
        masks = compute_action_masks_from_obs(obs, self.config)
        if not bool(masks["action_type_mask"][1]) or self.rng.random() > self.deploy_prob:
            return Action.wait()
        legal_slots = [i for i in range(4) if bool(masks["card_mask"][i])]
        if not legal_slots:
            return Action.wait()
        slot = self.rng.choice(legal_slots)
        ys, xs = np.where(masks["spatial_masks"][slot])
        if len(ys) == 0:
            return Action.wait()
        idx = self.rng.randrange(len(ys))
        return Action(action_type=1, card_slot=slot, x_bin=int(xs[idx]), y_bin=int(ys[idx]))


class TeacherPolicy:
    """Base class for transparent rule-based Clash-style teachers."""

    strategy_name: str = "balanced"

    def __init__(self, seed: int = 42, model_config: Optional[ModelConfig] = None):
        self.rng = random.Random(seed)
        self.config = model_config or ModelConfig()
        self.label = f"Scripted Baseline ({self.strategy_name.title()})"

    def _find_slot(self, obs: CanonicalObservation, masks: dict, candidates: List[str]) -> Optional[int]:
        for target_cid in candidates:
            for slot, cid in enumerate(obs.hand_cards):
                if cid == target_cid and bool(masks["card_mask"][slot]):
                    return slot
        return None

    def _affordable_slots(self, masks: dict) -> List[int]:
        return [s for s in range(4) if bool(masks["card_mask"][s])]

    def _make_deploy(
        self,
        masks: dict,
        slot: int,
        cx: float,
        cy: float,
    ) -> Action:
        dx, dy = _coord_to_bin(cx, cy, self.config)
        xb, yb = _snap_to_legal_bin(masks["spatial_masks"][slot], dx, dy)
        return Action(action_type=1, card_slot=slot, x_bin=xb, y_bin=yb)

    def _analyze_threats(self, obs: CanonicalObservation) -> dict:
        """Group enemy troops into left/right threats and detect high-value spell clusters."""
        left_enemies = [t for t in obs.enemy_troops if t["x"] < ARENA_WIDTH * 0.5]
        right_enemies = [t for t in obs.enemy_troops if t["x"] >= ARENA_WIDTH * 0.5]

        left_danger = sum(t["hp"] * (1.5 if t["y"] > 16.0 else 0.7) for t in left_enemies)
        right_danger = sum(t["hp"] * (1.5 if t["y"] > 16.0 else 0.7) for t in right_enemies)

        # Find densest enemy cluster for Fireball
        best_cluster = None
        best_score = 0.0
        for e in obs.enemy_troops:
            nearby = [
                other for other in obs.enemy_troops
                if math.hypot(other["x"] - e["x"], other["y"] - e["y"]) <= 2.6
            ]
            score = sum(min(350.0, other["hp"]) for other in nearby)
            # Bonus if enemy tower is also within blast radius
            for etw in obs.enemy_towers:
                if etw["alive"] and math.hypot(etw["x"] - e["x"], etw["y"] - e["y"]) <= 3.0:
                    score += 180.0
            if len(nearby) >= 2 and score > best_score:
                best_score = score
                avg_x = sum(o["x"] for o in nearby) / len(nearby)
                avg_y = sum(o["y"] for o in nearby) / len(nearby)
                best_cluster = (avg_x, avg_y, len(nearby), score)

        # Weakest standing enemy princess tower for lane choice
        alive_enemy_princess = [
            tw for tw in obs.enemy_towers if tw["alive"] and tw["role"] != "king"
        ]
        if alive_enemy_princess:
            weakest_tw = min(alive_enemy_princess, key=lambda tw: tw["hp"])
            attack_lane_x = weakest_tw["x"]
        else:
            attack_lane_x = 9.0

        return {
            "left_enemies": left_enemies,
            "right_enemies": right_enemies,
            "left_danger": left_danger,
            "right_danger": right_danger,
            "fireball_target": best_cluster,
            "attack_lane_x": attack_lane_x,
        }

    def __call__(self, obs: CanonicalObservation, engine=None, player_id: int = 1) -> Action:
        raise NotImplementedError


class DefensiveTeacher(TeacherPolicy):
    """Waits for threats, defends with optimal counters, and avoids elixir waste."""

    strategy_name = "defensive"

    def __call__(self, obs: CanonicalObservation, engine=None, player_id: int = 1) -> Action:
        masks = compute_action_masks_from_obs(obs, self.config)
        if not bool(masks["action_type_mask"][1]):
            return Action.wait()

        info = self._analyze_threats(obs)

        # 1. Fireball dense pushes
        fb_slot = self._find_slot(obs, masks, ["fireball"])
        if fb_slot is not None and info["fireball_target"] is not None:
            fx, fy, count, score = info["fireball_target"]
            if count >= 3 or score >= 450.0:
                return self._make_deploy(masks, fb_slot, fx, fy)

        # 2. Defend whichever lane has active threat near or past river
        max_danger = max(info["left_danger"], info["right_danger"])
        if max_danger > 120.0:
            is_left = info["left_danger"] >= info["right_danger"]
            lane_enemies = info["left_enemies"] if is_left else info["right_enemies"]
            front_enemy = max(lane_enemies, key=lambda t: t["y"])
            if front_enemy["y"] >= 12.5:
                swarm = len(lane_enemies) >= 3
                priority = (
                    ["cyclone_warden", "archers", "spear_raiders", "knight", "skeleton_squad", "iron_sentinel"]
                    if swarm
                    else ["iron_sentinel", "skeleton_squad", "knight", "cyclone_warden", "archers", "spear_raiders"]
                )
                slot = self._find_slot(obs, masks, priority)
                if slot is not None:
                    def_x = 3.5 if is_left else 14.5
                    def_y = min(28.0, max(19.0, front_enemy["y"] + 2.5))
                    return self._make_deploy(masks, slot, def_x, def_y)

        # 3. Prevent capping at 10 elixir: cycle cheap unit or tank in back
        if obs.elixir >= 9.0:
            slot = self._find_slot(
                obs, masks, ["archers", "spear_raiders", "knight", "giant", "cyclone_warden"]
            )
            if slot is not None:
                lane_x = info["attack_lane_x"]
                return self._make_deploy(masks, slot, lane_x, 29.0)

        return Action.wait()


class OffensiveTeacher(TeacherPolicy):
    """Applies relentless bridge pressure with tank + ranged support combos."""

    strategy_name = "offensive"

    def __call__(self, obs: CanonicalObservation, engine=None, player_id: int = 1) -> Action:
        masks = compute_action_masks_from_obs(obs, self.config)
        if not bool(masks["action_type_mask"][1]):
            return Action.wait()

        info = self._analyze_threats(obs)
        lane_x = info["attack_lane_x"]
        if lane_x == 9.0:
            lane_x = 3.5 if self.rng.random() < 0.5 else 14.5

        # Pocket bridge or normal bridge Y
        left_p, right_p = obs.unlocked_pockets
        pocket_ready = (lane_x < 9.0 and left_p) or (lane_x >= 9.0 and right_p)
        push_y = 13.0 if pocket_ready else 18.2

        # Emergency defense only if enemy is right on tower
        urgent = [t for t in obs.enemy_troops if t["y"] >= 22.0]
        if urgent:
            e = urgent[0]
            slot = self._find_slot(obs, masks, ["skeleton_squad", "iron_sentinel", "cyclone_warden", "knight", "spear_raiders"])
            if slot is not None:
                return self._make_deploy(masks, slot, e["x"], min(28.0, e["y"] + 2.0))

        # Fireball tower + defenders
        fb_slot = self._find_slot(obs, masks, ["fireball"])
        if fb_slot is not None and info["fireball_target"] is not None:
            fx, fy, count, score = info["fireball_target"]
            if score >= 360.0:
                return self._make_deploy(masks, fb_slot, fx, fy)

        # Support an existing forward push
        forward_allies = [t for t in obs.friendly_troops if t["y"] <= 20.0]
        if forward_allies and obs.elixir >= 3.0:
            lead = min(forward_allies, key=lambda t: t["y"])
            slot = self._find_slot(obs, masks, ["archers", "spear_raiders", "iron_sentinel", "cyclone_warden"])
            if slot is not None:
                return self._make_deploy(masks, slot, lead["x"], max(18.0, lead["y"] + 1.8))

        # Start bridge push when holding enough elixir
        if obs.elixir >= 5.5 or (obs.double_elixir and obs.elixir >= 4.0):
            slot = self._find_slot(
                obs, masks, ["giant", "iron_sentinel", "knight", "cyclone_warden", "spear_raiders", "archers"]
            )
            if slot is not None:
                return self._make_deploy(masks, slot, lane_x, push_y)

        return Action.wait()


class BalancedTeacher(TeacherPolicy):
    """Defends threats efficiently, then counter-pushes with surviving troops."""

    strategy_name = "balanced"

    def __call__(self, obs: CanonicalObservation, engine=None, player_id: int = 1) -> Action:
        masks = compute_action_masks_from_obs(obs, self.config)
        if not bool(masks["action_type_mask"][1]):
            return Action.wait()

        info = self._analyze_threats(obs)

        # 1. High-value Fireball
        fb_slot = self._find_slot(obs, masks, ["fireball"])
        if fb_slot is not None and info["fireball_target"] is not None:
            fx, fy, count, score = info["fireball_target"]
            if score >= 400.0:
                return self._make_deploy(masks, fb_slot, fx, fy)

        # 2. Active defense on friendly side
        if max(info["left_danger"], info["right_danger"]) > 150.0:
            is_left = info["left_danger"] >= info["right_danger"]
            enemies = info["left_enemies"] if is_left else info["right_enemies"]
            lead = max(enemies, key=lambda t: t["y"])
            if lead["y"] >= 14.5:
                has_tank = any(e["hp"] > 500 for e in enemies)
                is_swarm = len(enemies) >= 3
                if is_swarm:
                    prio = ["cyclone_warden", "spear_raiders", "archers", "knight"]
                elif has_tank:
                    prio = ["iron_sentinel", "skeleton_squad", "cyclone_warden", "archers", "knight"]
                else:
                    prio = ["knight", "archers", "cyclone_warden", "spear_raiders"]
                slot = self._find_slot(obs, masks, prio)
                if slot is not None:
                    dx = 3.5 if is_left else 14.5
                    dy = min(27.5, max(19.5, lead["y"] + 2.0))
                    return self._make_deploy(masks, slot, dx, dy)

        # 3. Reinforce surviving counter-push across river
        pushing = [t for t in obs.friendly_troops if t["y"] < 17.5 and t["hp"] > 120]
        if pushing and obs.elixir >= 4.0:
            lead = min(pushing, key=lambda t: t["y"])
            slot = self._find_slot(obs, masks, ["archers", "spear_raiders", "knight", "iron_sentinel"])
            if slot is not None:
                return self._make_deploy(masks, slot, lead["x"], 18.5)

        # 4. Build controlled push from back at high elixir
        threshold = 5.5 if obs.double_elixir else 7.6
        if obs.elixir >= threshold:
            slot = self._find_slot(
                obs, masks, ["giant", "knight", "cyclone_warden", "archers", "spear_raiders", "iron_sentinel"]
            )
            if slot is not None:
                y_start = 28.5 if obs.hand_cards[slot] in ("giant", "knight", "archers") else 21.0
                return self._make_deploy(masks, slot, info["attack_lane_x"], y_start)

        return Action.wait()


class ResourceTeacher(TeacherPolicy):
    """Focuses on elixir efficiency, cheap backline cycles, and never leaking elixir."""

    strategy_name = "resource"

    def __call__(self, obs: CanonicalObservation, engine=None, player_id: int = 1) -> Action:
        masks = compute_action_masks_from_obs(obs, self.config)
        if not bool(masks["action_type_mask"][1]):
            return Action.wait()

        info = self._analyze_threats(obs)

        # Defend threats near tower with cheapest adequate counter
        near_threat = [t for t in obs.enemy_troops if t["y"] >= 18.0]
        if near_threat:
            lead = max(near_threat, key=lambda t: t["y"])
            prio = ["spear_raiders", "skeleton_squad", "archers", "knight", "cyclone_warden", "iron_sentinel"]
            slot = self._find_slot(obs, masks, prio)
            if slot is not None:
                return self._make_deploy(masks, slot, lead["x"], min(28.0, lead["y"] + 2.5))

        # High-value Fireball only when hitting >= 2 units + tower
        fb_slot = self._find_slot(obs, masks, ["fireball"])
        if fb_slot is not None and info["fireball_target"] is not None:
            fx, fy, count, score = info["fireball_target"]
            if count >= 3 or score >= 500.0:
                return self._make_deploy(masks, fb_slot, fx, fy)

        # Cycle near elixir cap or launch heavy tank at 9+ elixir
        if obs.elixir >= 8.7:
            slot = self._find_slot(
                obs, masks, ["giant", "spear_raiders", "archers", "knight", "cyclone_warden", "iron_sentinel"]
            )
            if slot is not None:
                return self._make_deploy(masks, slot, info["attack_lane_x"], 29.0)

        return Action.wait()


TEACHER_CLASSES = {
    "defensive": DefensiveTeacher,
    "offensive": OffensiveTeacher,
    "balanced": BalancedTeacher,
    "resource": ResourceTeacher,
}


def make_teacher(strategy: str = "balanced", seed: int = 42, model_config: Optional[ModelConfig] = None):
    """Instantiate a scripted teacher/baseline opponent by strategy key."""
    if strategy == "random":
        return RandomLegalPolicy(seed=seed, model_config=model_config)
    cls = TEACHER_CLASSES.get(strategy.lower(), BalancedTeacher)
    return cls(seed=seed, model_config=model_config)
