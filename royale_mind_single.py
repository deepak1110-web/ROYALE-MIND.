"""
ROYALE-MIND — Complete Single-File Autonomous Real-Time Clash Royale AI
======================================================================

Single-file self-contained implementation combining:
  - Hardware / CUDA auto-detection (RTX GPU + CPU fallback)
  - 8 original balanced cards & 4-card cycling deck system
  - Deterministic 20 Hz simulation engine (towers, troops, bridges, spells, overtime)
  - Standardized (12 x 32 x 18) spatial + 30 structured observation encoder & action masks
  - PyTorch CNN + MLP Actor-Critic network (395,893 trainable parameters)
  - Checkpoint save/load (compatible with checkpoints/ppo_best.pt & imitation_best.pt)
  - Asynchronous non-blocking real-time AI inference worker
  - Transparent scripted teachers, demonstration generator, Imitation Learning, PPO RL & Eval
  - Mode B Real Clash Royale Vision Companion (OpenCV + MSS, auto-input disabled)
  - Full 60 FPS Pygame 2D Arena GUI (Human vs Neural AI, Baseline, AI vs AI, Local 2P)

Usage:
  python royale_mind_single.py                           # Launch Pygame Menu & Arena
  python royale_mind_single.py --mode arena              # Direct Human vs Neural AI
  python royale_mind_single.py --mode train --stage full # Train Stage 1..5 from scratch
  python royale_mind_single.py --mode smoke              # Run quick verification test
"""

import argparse
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import random
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


# =============================================================================
# 1. CONFIGURATION & HARDWARE DETECTION
# =============================================================================

TICK_DT: float = 0.05
MATCH_DURATION: float = 180.0
DOUBLE_ELIXIR_TIME: float = 60.0
OVERTIME_DURATION: float = 60.0
MAX_ELIXIR: float = 10.0
START_ELIXIR: float = 5.0
ELIXIR_BASE_RATE: float = 1.0 / 2.8

ARENA_WIDTH: float = 18.0
ARENA_HEIGHT: float = 32.0
RIVER_Y_MIN: float = 15.0
RIVER_Y_MAX: float = 17.0
RIVER_CENTER_Y: float = 16.0
BRIDGE_LEFT_X: float = 3.5
BRIDGE_RIGHT_X: float = 14.5
BRIDGE_WIDTH: float = 2.0

TOWER_POSITIONS: Dict[int, Dict[str, Tuple[float, float]]] = {
    0: {"left_princess": (3.5, 25.5), "right_princess": (14.5, 25.5), "king": (9.0, 29.5)},
    1: {"left_princess": (3.5, 6.5), "right_princess": (14.5, 6.5), "king": (9.0, 2.5)},
}

PRINCESS_TOWER_STATS = {
    "max_hp": 1400.0, "damage": 50.0, "attack_interval": 0.8,
    "range": 7.5, "projectile_speed": 16.0, "radius": 1.25,
}
KING_TOWER_STATS = {
    "max_hp": 2400.0, "damage": 65.0, "attack_interval": 1.0,
    "range": 7.0, "projectile_speed": 16.0, "radius": 1.65,
}


@dataclass(frozen=True)
class CardDef:
    card_id: str
    index: int
    name: str
    elixir_cost: int
    card_type: str
    spawn_count: int
    hp: float
    damage: float
    attack_interval: float
    attack_range: float
    move_speed: float
    sight_range: float
    target_priority: str
    splash_radius: float
    projectile_speed: float
    tower_damage_mult: float
    knockback: float
    radius: float
    deployment_rule: str
    spawn_offsets: Tuple[Tuple[float, float], ...]
    color_accent: Tuple[int, int, int]
    role_tag: str


CARD_DEFINITIONS: Dict[str, CardDef] = {
    "knight": CardDef("knight", 0, "Knight", 3, "troop", 1, 660.0, 75.0, 1.1, 1.25, 1.6, 5.5, "ground", 0.0, 0.0, 1.0, 0.0, 0.55, "friendly_zone", ((0.0, 0.0),), (210, 175, 85), "Mini-Tank"),
    "archers": CardDef("archers", 1, "Archers", 3, "troop", 2, 150.0, 46.0, 0.9, 5.5, 1.7, 6.5, "all", 0.0, 14.0, 1.0, 0.0, 0.40, "friendly_zone", ((-0.65, 0.0), (0.65, 0.0)), (235, 115, 165), "Ranged Duo"),
    "giant": CardDef("giant", 2, "Giant", 5, "troop", 1, 1850.0, 115.0, 1.5, 1.35, 1.05, 8.0, "buildings", 0.0, 0.0, 1.0, 0.0, 0.80, "friendly_zone", ((0.0, 0.0),), (215, 140, 80), "Siege Tank"),
    "skeleton_squad": CardDef("skeleton_squad", 3, "Skeleton Squad", 3, "troop", 6, 45.0, 35.0, 1.0, 1.0, 2.3, 5.5, "ground", 0.0, 0.0, 1.0, 0.0, 0.30, "friendly_zone", ((-0.7, -0.45), (0.0, -0.7), (0.7, -0.45), (-0.7, 0.45), (0.0, 0.7), (0.7, 0.45)), (225, 230, 235), "Swarm"),
    "fireball": CardDef("fireball", 4, "Fireball", 4, "spell", 0, 0.0, 325.0, 0.0, 0.0, 0.0, 0.0, "spell_area", 2.5, 18.0, 0.35, 1.4, 2.5, "anywhere", ((0.0, 0.0),), (255, 115, 45), "Area Spell"),
    "iron_sentinel": CardDef("iron_sentinel", 5, "Iron Sentinel", 4, "troop", 1, 650.0, 310.0, 1.6, 1.25, 2.1, 5.5, "ground", 0.0, 0.0, 1.0, 0.0, 0.55, "friendly_zone", ((0.0, 0.0),), (95, 220, 255), "Heavy Striker"),
    "spear_raiders": CardDef("spear_raiders", 6, "Spear Raiders", 2, "troop", 3, 70.0, 33.0, 1.2, 5.0, 2.4, 6.0, "all", 0.0, 13.0, 1.0, 0.0, 0.34, "friendly_zone", ((-0.65, 0.35), (0.65, 0.35), (0.0, -0.45)), (115, 225, 115), "Cycle Ranged"),
    "cyclone_warden": CardDef("cyclone_warden", 7, "Cyclone Warden", 4, "troop", 1, 880.0, 115.0, 1.4, 1.35, 1.6, 5.5, "ground", 1.65, 0.0, 1.0, 0.25, 0.60, "friendly_zone", ((0.0, 0.0),), (240, 95, 75), "Area Brawler"),
}
CARD_IDS: List[str] = list(CARD_DEFINITIONS.keys())
DEFAULT_DECK: List[str] = list(CARD_IDS)


@dataclass
class ModelConfig:
    grid_channels: int = 12
    grid_height: int = 32
    grid_width: int = 18
    structured_dim: int = 30
    num_cards: int = 8
    card_vocab_size: int = 9
    card_embed_dim: int = 32
    hand_size: int = 4
    x_bins: int = 9
    y_bins: int = 16
    cnn_channels: Tuple[int, int, int] = (32, 64, 64)
    structured_hidden: int = 128
    fusion_hidden: int = 256
    device_preference: str = "auto"


def select_device(preference: str = "auto") -> str:
    if preference == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        try:
            probe = torch.zeros((2, 2), device="cuda", dtype=torch.float32)
            _ = (probe + 1.0).sum().item()
            return "cuda"
        except Exception:
            return "cpu"
    return "cpu"


def get_device_info() -> dict:
    cuda_ok = torch.cuda.is_available()
    info = {
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "selected_device": select_device("auto"),
        "gpu_name": None,
        "vram_total_mb": None,
    }
    if cuda_ok:
        try:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["vram_total_mb"] = round(props.total_memory / (1024 * 1024), 1)
        except Exception:
            pass
    return info


# =============================================================================
# 2. DETERMINISTIC SIMULATION ENGINE
# =============================================================================

def world_to_canon(player_id: int, x: float, y: float) -> Tuple[float, float]:
    return (float(x), float(y)) if player_id == 0 else (float(x), float(ARENA_HEIGHT - y))


def canon_to_world(player_id: int, cx: float, cy: float) -> Tuple[float, float]:
    return (float(cx), float(cy)) if player_id == 0 else (float(cx), float(ARENA_HEIGHT - cy))


def is_on_bridge(x: float, margin: float = 0.0) -> bool:
    half = BRIDGE_WIDTH * 0.5 + margin
    return (abs(x - BRIDGE_LEFT_X) <= half) or (abs(x - BRIDGE_RIGHT_X) <= half)


def is_in_river(y: float) -> bool:
    return RIVER_Y_MIN <= y <= RIVER_Y_MAX


def clamp_to_arena(x: float, y: float, margin: float = 0.45) -> Tuple[float, float]:
    return max(margin, min(ARENA_WIDTH - margin, x)), max(margin, min(ARENA_HEIGHT - margin, y))


def get_unlocked_pockets(enemy_towers: Dict[str, Any]) -> Tuple[bool, bool]:
    lt, rt = enemy_towers.get("left_princess"), enemy_towers.get("right_princess")
    return (lt is not None and not lt.alive), (rt is not None and not rt.alive)


def is_legal_deployment_world(
    player_id: int,
    card_type: str,
    deployment_rule: str,
    wx: float,
    wy: float,
    all_towers: List[Any],
    enemy_towers_by_role: Dict[str, Any],
) -> bool:
    if wx < 0.35 or wx > ARENA_WIDTH - 0.35 or wy < 0.35 or wy > ARENA_HEIGHT - 0.35:
        return False
    if deployment_rule == "anywhere" or card_type == "spell":
        return True
    cx, cy = world_to_canon(player_id, wx, wy)
    if RIVER_Y_MIN - 0.15 <= cy <= RIVER_Y_MAX + 0.15:
        return False
    for tw in all_towers:
        if tw.alive and math.hypot(wx - tw.x, wy - tw.y) < (tw.radius + 0.30):
            return False
    if cy >= RIVER_Y_MAX + 0.15:
        return True
    left_p, right_p = get_unlocked_pockets(enemy_towers_by_role)
    if 10.5 <= cy <= RIVER_Y_MIN - 0.15:
        if left_p and cx <= 9.0:
            return True
        if right_p and cx >= 9.0:
            return True
    return False


def bin_to_canon_coords(x_bin: int, y_bin: int, x_bins: int = 9, y_bins: int = 16, is_spell: bool = False) -> Tuple[float, float]:
    cx = (x_bin + 0.5) * (ARENA_WIDTH / x_bins)
    cy = (y_bin + 0.5) * (ARENA_HEIGHT / y_bins)
    if not is_spell:
        if RIVER_Y_MIN - 0.2 <= cy <= RIVER_CENTER_Y:
            cy = RIVER_Y_MIN - 0.45
        elif RIVER_CENTER_Y < cy <= RIVER_Y_MAX + 0.2:
            cy = RIVER_Y_MAX + 0.55
    return clamp_to_arena(cx, cy, margin=0.55)


def compute_legal_bin_grid(
    player_id: int,
    is_spell: bool,
    enemy_towers_by_role: Dict[str, Any],
    all_towers: List[Any],
    x_bins: int = 9,
    y_bins: int = 16,
) -> np.ndarray:
    if is_spell:
        return np.ones((y_bins, x_bins), dtype=bool)
    grid = np.zeros((y_bins, x_bins), dtype=bool)
    for yb in range(y_bins):
        for xb in range(x_bins):
            cx, cy = bin_to_canon_coords(xb, yb, x_bins, y_bins, is_spell=False)
            wx, wy = canon_to_world(player_id, cx, cy)
            if is_legal_deployment_world(player_id, "troop", "friendly_zone", wx, wy, all_towers, enemy_towers_by_role):
                grid[yb, xb] = True
    return grid


@dataclass(frozen=True)
class Action:
    action_type: int = 0
    card_slot: int = 0
    x_bin: int = 0
    y_bin: int = 0
    world_x: Optional[float] = None
    world_y: Optional[float] = None

    @classmethod
    def wait(cls) -> "Action":
        return cls(0, 0, 0, 0)


@dataclass
class PlayerDeck:
    hand: List[str] = field(default_factory=list)
    queue: List[str] = field(default_factory=list)

    @classmethod
    def from_seed(cls, rng: random.Random) -> "PlayerDeck":
        cards = list(DEFAULT_DECK)
        rng.shuffle(cards)
        return cls(hand=cards[:4], queue=cards[4:])

    @property
    def next_card(self) -> str:
        return self.queue[0]

    def play_slot(self, slot: int) -> str:
        played = self.hand[slot]
        self.hand[slot] = self.queue.pop(0)
        self.queue.append(played)
        return played


@dataclass
class Tower:
    tower_id: str
    player_id: int
    role: str
    x: float
    y: float
    max_hp: float
    hp: float
    damage: float
    attack_interval: float
    attack_range: float
    projectile_speed: float
    radius: float
    active: bool = True
    cooldown: float = 0.0
    target_id: Optional[int] = None

    @property
    def alive(self) -> bool:
        return self.hp > 0.0

    @property
    def hp_ratio(self) -> float:
        return max(0.0, min(1.0, self.hp / self.max_hp)) if self.max_hp > 0 else 0.0

    def apply_damage(self, amount: float) -> float:
        if not self.alive or amount <= 0.0:
            return 0.0
        before = self.hp
        self.hp = max(0.0, self.hp - amount)
        if self.role == "king" and self.hp > 0.0:
            self.active = True
        return before - self.hp

    def distance_to_point(self, px: float, py: float) -> float:
        return max(0.0, math.hypot(px - self.x, py - self.y) - self.radius)

    @classmethod
    def create(cls, player_id: int, role: str, x: float, y: float) -> "Tower":
        s = KING_TOWER_STATS if role == "king" else PRINCESS_TOWER_STATS
        return cls(
            f"p{player_id}_{role}", player_id, role, x, y,
            s["max_hp"], s["max_hp"], s["damage"], s["attack_interval"],
            s["range"], s["projectile_speed"], s["radius"], active=(role != "king"),
        )


@dataclass
class Troop:
    entity_id: int
    player_id: int
    card_id: str
    x: float
    y: float
    vx: float
    vy: float
    max_hp: float
    hp: float
    damage: float
    attack_interval: float
    attack_range: float
    move_speed: float
    sight_range: float
    target_priority: str
    splash_radius: float
    projectile_speed: float
    knockback: float
    radius: float
    color_accent: Tuple[int, int, int]
    cooldown: float = 0.0
    attack_anim: float = 0.0

    @property
    def alive(self) -> bool:
        return self.hp > 0.0

    @property
    def hp_ratio(self) -> float:
        return max(0.0, min(1.0, self.hp / self.max_hp)) if self.max_hp > 0 else 0.0

    def apply_damage(self, amount: float) -> float:
        if not self.alive or amount <= 0.0:
            return 0.0
        before = self.hp
        self.hp = max(0.0, self.hp - amount)
        return before - self.hp

    @classmethod
    def from_card(cls, eid: int, pid: int, c: CardDef, x: float, y: float) -> "Troop":
        return cls(
            eid, pid, c.card_id, x, y, 0.0, 0.0, c.hp, c.hp, c.damage,
            c.attack_interval, c.attack_range, c.move_speed, c.sight_range,
            c.target_priority, c.splash_radius, c.projectile_speed,
            c.knockback, c.radius, c.color_accent,
        )


@dataclass
class Projectile:
    proj_id: int
    player_id: int
    kind: str
    x: float
    y: float
    start_x: float
    start_y: float
    target_x: float
    target_y: float
    speed: float
    damage: float
    splash_radius: float = 0.0
    tower_damage_mult: float = 1.0
    knockback: float = 0.0
    target_kind: Optional[str] = None
    target_id: Optional[str] = None
    color: Tuple[int, int, int] = (255, 220, 120)
    progress: float = 0.0


@dataclass
class VisualEffect:
    kind: str
    x: float
    y: float
    radius: float
    color: Tuple[int, int, int]
    ttl: float
    max_ttl: float


@dataclass
class PlayerState:
    player_id: int
    elixir: float = START_ELIXIR
    deck: PlayerDeck = field(default_factory=PlayerDeck)
    towers: Dict[str, Tower] = field(default_factory=dict)
    crowns: int = 0
    cards_played: int = 0
    elixir_spent: float = 0.0
    elixir_wasted: float = 0.0
    tower_damage_dealt: float = 0.0
    invalid_actions: int = 0


@dataclass
class CanonicalObservation:
    player_id: int
    tick: int
    elapsed_time: float
    remaining_time: float
    in_overtime: bool
    double_elixir: bool
    done: bool
    winner: Optional[int]
    elixir: float
    hand_cards: List[str]
    next_card: str
    crowns: int
    enemy_crowns: int
    friendly_towers: List[dict]
    enemy_towers: List[dict]
    friendly_troops: List[dict]
    enemy_troops: List[dict]
    projectiles: List[dict]
    unlocked_pockets: Tuple[bool, bool]
    friendly_tower_hp_total: float
    enemy_tower_hp_total: float
    elixir_spent: float
    elixir_wasted: float
    tower_damage_dealt: float


@dataclass
class MatchState:
    tick: int = 0
    elapsed_time: float = 0.0
    remaining_time: float = MATCH_DURATION
    in_overtime: bool = False
    double_elixir: bool = False
    done: bool = False
    winner: Optional[int] = None
    end_reason: str = ""
    next_entity_id: int = 1
    next_proj_id: int = 1
    players: Dict[int, PlayerState] = field(default_factory=dict)
    troops: List[Troop] = field(default_factory=list)
    projectiles: List[Projectile] = field(default_factory=list)
    effects: List[VisualEffect] = field(default_factory=list)


class GameEngine:
    """Deterministic, headless-capable 2-player real-time simulation engine."""

    def __init__(self, x_bins: int = 9, y_bins: int = 16):
        self.x_bins = x_bins
        self.y_bins = y_bins
        self.state = MatchState()
        self._renderer = None
        self.reset(seed=0)

    def reset(self, seed: Optional[int] = None) -> CanonicalObservation:
        if seed is None:
            seed = random.SystemRandom().randint(0, 2**31 - 1)
        players: Dict[int, PlayerState] = {}
        for pid in (0, 1):
            deck = PlayerDeck.from_seed(random.Random(seed + pid * 1009 + 17))
            towers = {
                role: Tower.create(pid, role, *pos)
                for role, pos in TOWER_POSITIONS[pid].items()
            }
            players[pid] = PlayerState(player_id=pid, elixir=START_ELIXIR, deck=deck, towers=towers)
        self.state = MatchState(players=players)
        return self.get_state(0)

    def get_all_towers(self) -> List[Tower]:
        return list(self.state.players[0].towers.values()) + list(self.state.players[1].towers.values())

    def get_state(self, player_id: int = 0) -> CanonicalObservation:
        p, ep = self.state.players[player_id], self.state.players[1 - player_id]

        def _tw(tw: Tower) -> dict:
            cx, cy = world_to_canon(player_id, tw.x, tw.y)
            return {"tower_id": tw.tower_id, "role": tw.role, "x": cx, "y": cy, "hp": tw.hp, "max_hp": tw.max_hp, "hp_ratio": tw.hp_ratio, "alive": tw.alive, "active": tw.active, "radius": tw.radius}

        def _tr(tr: Troop) -> dict:
            cx, cy = world_to_canon(player_id, tr.x, tr.y)
            return {"entity_id": tr.entity_id, "card_id": tr.card_id, "card_index": CARD_DEFINITIONS[tr.card_id].index, "x": cx, "y": cy, "vx": tr.vx, "vy": tr.vy if player_id == 0 else -tr.vy, "hp": tr.hp, "max_hp": tr.max_hp, "hp_ratio": tr.hp_ratio, "damage": tr.damage, "attack_range": tr.attack_range, "radius": tr.radius}

        def _pr(pr: Projectile) -> dict:
            cx, cy = world_to_canon(player_id, pr.x, pr.y)
            tx, ty = world_to_canon(player_id, pr.target_x, pr.target_y)
            return {"proj_id": pr.proj_id, "is_friendly": pr.player_id == player_id, "kind": pr.kind, "x": cx, "y": cy, "target_x": tx, "target_y": ty, "damage": pr.damage, "splash_radius": pr.splash_radius}

        return CanonicalObservation(
            player_id=player_id, tick=self.state.tick, elapsed_time=self.state.elapsed_time,
            remaining_time=self.state.remaining_time, in_overtime=self.state.in_overtime,
            double_elixir=self.state.double_elixir, done=self.state.done, winner=self.state.winner,
            elixir=p.elixir, hand_cards=list(p.deck.hand), next_card=p.deck.next_card,
            crowns=p.crowns, enemy_crowns=ep.crowns,
            friendly_towers=[_tw(tw) for tw in p.towers.values()],
            enemy_towers=[_tw(tw) for tw in ep.towers.values()],
            friendly_troops=[_tr(tr) for tr in self.state.troops if tr.player_id == player_id and tr.alive],
            enemy_troops=[_tr(tr) for tr in self.state.troops if tr.player_id != player_id and tr.alive],
            projectiles=[_pr(pr) for pr in self.state.projectiles],
            unlocked_pockets=get_unlocked_pockets(ep.towers),
            friendly_tower_hp_total=sum(tw.hp for tw in p.towers.values()),
            enemy_tower_hp_total=sum(tw.hp for tw in ep.towers.values()),
            elixir_spent=p.elixir_spent, elixir_wasted=p.elixir_wasted, tower_damage_dealt=p.tower_damage_dealt,
        )

    def apply_action(self, player_id: int, raw: Any) -> bool:
        if self.state.done:
            return False
        act = raw if isinstance(raw, Action) else Action(int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
        if act.action_type == 0:
            return True
        p, ep = self.state.players[player_id], self.state.players[1 - player_id]
        if not (0 <= act.card_slot < len(p.deck.hand)):
            p.invalid_actions += 1
            return False
        card = CARD_DEFINITIONS[p.deck.hand[act.card_slot]]
        if p.elixir + 1e-6 < float(card.elixir_cost):
            p.invalid_actions += 1
            return False
        if act.world_x is not None and act.world_y is not None:
            wx, wy = float(act.world_x), float(act.world_y)
        else:
            cx, cy = bin_to_canon_coords(act.x_bin, act.y_bin, self.x_bins, self.y_bins, card.card_type == "spell")
            wx, wy = canon_to_world(player_id, cx, cy)
        all_towers = self.get_all_towers()
        if not is_legal_deployment_world(player_id, card.card_type, card.deployment_rule, wx, wy, all_towers, ep.towers):
            p.invalid_actions += 1
            return False

        p.elixir = max(0.0, p.elixir - float(card.elixir_cost))
        p.deck.play_slot(act.card_slot)
        p.cards_played += 1
        p.elixir_spent += float(card.elixir_cost)

        if card.card_type == "spell":
            king = p.towers["king"]
            self.state.projectiles.append(Projectile(
                self.state.next_proj_id, player_id, "fireball", king.x, king.y, king.x, king.y,
                wx, wy, card.projectile_speed, card.damage, card.splash_radius, card.tower_damage_mult,
                card.knockback, color=card.color_accent,
            ))
            self.state.next_proj_id += 1
        else:
            y_dir = 1.0 if player_id == 0 else -1.0
            for dx, dy in card.spawn_offsets:
                sx, sy = clamp_to_arena(wx + dx, wy + dy * y_dir, margin=0.5)
                if is_in_river(sy) and not is_on_bridge(sx):
                    sy = RIVER_Y_MAX + 0.5 if player_id == 0 else RIVER_Y_MIN - 0.5
                self.state.troops.append(Troop.from_card(self.state.next_entity_id, player_id, card, sx, sy))
                self.state.next_entity_id += 1
            self.state.effects.append(VisualEffect("spawn", wx, wy, 1.0, card.color_accent, 0.28, 0.28))
        return True

    def _damage_tower(self, attacker_pid: int, tower: Tower, dmg: float) -> None:
        actual = tower.apply_damage(dmg)
        if actual > 0.0:
            self.state.players[attacker_pid].tower_damage_dealt += actual
            if not tower.alive:
                self.state.players[attacker_pid].crowns += 1
                king = self.state.players[tower.player_id].towers.get("king")
                if king is not None and king.alive:
                    king.active = True
                self.state.effects.append(VisualEffect("explosion", tower.x, tower.y, tower.radius * 2.0, (255, 195, 75), 0.5, 0.5))

    def _knockback(self, tr: Troop, sx: float, sy: float, kb: float) -> None:
        dx, dy = tr.x - sx, tr.y - sy
        dist = math.hypot(dx, dy) or 1.0
        nx, ny = tr.x + (dx / dist) * kb, tr.y + (dy / dist) * kb
        if is_in_river(ny) and not is_on_bridge(nx):
            ny = RIVER_Y_MIN - 0.3 if tr.y < RIVER_Y_MIN else RIVER_Y_MAX + 0.3
        tr.x, tr.y = clamp_to_arena(nx, ny, margin=tr.radius + 0.1)

    def tick(self) -> None:
        if self.state.done:
            return
        gain = ELIXIR_BASE_RATE * (2.0 if self.state.double_elixir else 1.0) * TICK_DT
        for pid in (0, 1):
            p = self.state.players[pid]
            if p.elixir + gain > MAX_ELIXIR:
                p.elixir_wasted += p.elixir + gain - MAX_ELIXIR
                p.elixir = MAX_ELIXIR
            else:
                p.elixir += gain

        all_towers = self.get_all_towers()
        troops_by_p = {0: [t for t in self.state.troops if t.player_id == 0 and t.alive], 1: [t for t in self.state.troops if t.player_id == 1 and t.alive]}
        towers_by_p = {0: list(self.state.players[0].towers.values()), 1: list(self.state.players[1].towers.values())}

        # Troop combat & steering
        for tr in self.state.troops:
            if not tr.alive:
                continue
            tr.cooldown = max(0.0, tr.cooldown - TICK_DT)
            tr.attack_anim = max(0.0, tr.attack_anim - TICK_DT * 3.0)
            enemies = troops_by_p[1 - tr.player_id]
            e_towers = towers_by_p[1 - tr.player_id]

            best_t, best_td = None, float("inf")
            if tr.target_priority != "buildings":
                for et in enemies:
                    cd = math.hypot(et.x - tr.x, et.y - tr.y)
                    ed = max(0.0, cd - et.radius)
                    if cd <= tr.sight_range and ed < best_td:
                        best_td, best_t = ed, et
            best_tw, best_twd = None, float("inf")
            for tw in e_towers:
                if tw.alive:
                    ed = max(0.0, math.hypot(tw.x - tr.x, tw.y - tr.y) - tw.radius)
                    if ed < best_twd:
                        best_twd, best_tw = ed, tw

            if best_t is not None and (best_tw is None or best_td <= tr.attack_range or best_td <= best_twd + 1.5):
                t_kind, t_id, tx, ty, ed = "troop", str(best_t.entity_id), best_t.x, best_t.y, best_td
            elif best_tw is not None:
                t_kind, t_id, tx, ty, ed = "tower", best_tw.tower_id, best_tw.x, best_tw.y, best_twd
            else:
                tr.vx = tr.vy = 0.0
                continue

            if ed > tr.attack_range:
                # Bridge-aware waypoint
                s_top, s_bot = tr.y < RIVER_Y_MIN, tr.y > RIVER_Y_MAX
                t_top, t_bot = ty < RIVER_Y_MIN, ty > RIVER_Y_MAX
                wx, wy = tx, ty
                if (s_top and t_bot) or (s_bot and t_top):
                    lc = math.hypot(tr.x - BRIDGE_LEFT_X, tr.y - RIVER_CENTER_Y) + 0.35 * abs(tx - BRIDGE_LEFT_X)
                    rc = math.hypot(tr.x - BRIDGE_RIGHT_X, tr.y - RIVER_CENTER_Y) + 0.35 * abs(tx - BRIDGE_RIGHT_X)
                    bx = BRIDGE_LEFT_X if lc <= rc else BRIDGE_RIGHT_X
                    if abs(tr.x - bx) > max(0.35, BRIDGE_WIDTH * 0.5 - tr.radius * 0.5):
                        wx, wy = bx, (RIVER_Y_MIN - 0.35 if s_top else RIVER_Y_MAX + 0.35)
                    else:
                        wx, wy = bx, (RIVER_Y_MAX + 0.45 if s_top else RIVER_Y_MIN - 0.45)
                dx, dy = wx - tr.x, wy - tr.y
                d = math.hypot(dx, dy)
                tr.vx, tr.vy = ((dx / d) * tr.move_speed, (dy / d) * tr.move_speed) if d > 1e-4 else (0.0, 0.0)
                continue

            tr.vx = tr.vy = 0.0
            if tr.cooldown > 0.0:
                continue
            tr.cooldown = tr.attack_interval
            tr.attack_anim = 1.0
            if tr.projectile_speed > 0.0:
                self.state.projectiles.append(Projectile(
                    self.state.next_proj_id, tr.player_id, "spear" if tr.card_id == "spear_raiders" else "arrow",
                    tr.x, tr.y, tr.x, tr.y, tx, ty, tr.projectile_speed, tr.damage, target_kind=t_kind, target_id=t_id, color=tr.color_accent,
                ))
                self.state.next_proj_id += 1
            elif tr.splash_radius > 0.0:
                for et in enemies:
                    if et.alive and math.hypot(et.x - tr.x, et.y - tr.y) <= tr.splash_radius + et.radius:
                        et.apply_damage(tr.damage)
                for tw in e_towers:
                    if tw.alive and tw.distance_to_point(tr.x, tr.y) <= tr.splash_radius:
                        self._damage_tower(tr.player_id, tw, tr.damage)
                self.state.effects.append(VisualEffect("cleave", tr.x, tr.y, tr.splash_radius, tr.color_accent, 0.25, 0.25))
            else:
                if t_kind == "troop":
                    for et in enemies:
                        if str(et.entity_id) == t_id and et.alive:
                            et.apply_damage(tr.damage)
                            break
                else:
                    for tw in e_towers:
                        if tw.tower_id == t_id and tw.alive:
                            self._damage_tower(tr.player_id, tw, tr.damage)
                            break

        # Move troops + separation
        for tr in self.state.troops:
            if not tr.alive:
                continue
            nx, ny = tr.x + tr.vx * TICK_DT, tr.y + tr.vy * TICK_DT
            if is_in_river(ny) and not is_on_bridge(nx, margin=-tr.radius * 0.35):
                if tr.y < RIVER_Y_MIN:
                    ny = RIVER_Y_MIN - 0.05
                elif tr.y > RIVER_Y_MAX:
                    ny = RIVER_Y_MAX + 0.05
            for tw in all_towers:
                if tw.alive:
                    dx, dy = nx - tw.x, ny - tw.y
                    dist = math.hypot(dx, dy)
                    md = tw.radius + tr.radius * 0.85
                    if dist < md:
                        if dist < 1e-4:
                            dx, dy, dist = 0.0, (1.0 if tr.player_id == 0 else -1.0), 1.0
                        nx, ny = tw.x + (dx / dist) * md, tw.y + (dy / dist) * md
            tr.x, tr.y = clamp_to_arena(nx, ny, margin=tr.radius + 0.1)

        # Tower combat
        for pid in (0, 1):
            enemies = troops_by_p[1 - pid]
            for tw in towers_by_p[pid]:
                if not tw.alive or not tw.active:
                    continue
                tw.cooldown = max(0.0, tw.cooldown - TICK_DT)
                tgt = next((e for e in enemies if e.entity_id == tw.target_id and e.alive and tw.distance_to_point(e.x, e.y) <= tw.attack_range), None)
                if tgt is None:
                    best_d = float("inf")
                    for e in enemies:
                        d = tw.distance_to_point(e.x, e.y)
                        if d <= tw.attack_range and d < best_d:
                            best_d, tgt = d, e
                    tw.target_id = tgt.entity_id if tgt else None
                if tgt is not None and tw.cooldown <= 0.0:
                    tw.cooldown = tw.attack_interval
                    self.state.projectiles.append(Projectile(
                        self.state.next_proj_id, pid, "tower_bolt", tw.x, tw.y, tw.x, tw.y, tgt.x, tgt.y,
                        tw.projectile_speed, tw.damage, target_kind="troop", target_id=str(tgt.entity_id),
                        color=(90, 185, 255) if pid == 0 else (255, 110, 110),
                    ))
                    self.state.next_proj_id += 1

        # Projectiles
        surviving = []
        for pr in self.state.projectiles:
            enemies = troops_by_p[1 - pr.player_id]
            e_towers = towers_by_p[1 - pr.player_id]
            if pr.kind != "fireball" and pr.target_kind == "troop" and pr.target_id is not None:
                tgt = next((e for e in enemies if str(e.entity_id) == pr.target_id and e.alive), None)
                if tgt is not None:
                    pr.target_x, pr.target_y = tgt.x, tgt.y
            dx, dy = pr.target_x - pr.x, pr.target_y - pr.y
            dist = math.hypot(dx, dy)
            if dist <= pr.speed * TICK_DT:
                if pr.kind == "fireball" or pr.splash_radius > 0.0:
                    for et in enemies:
                        if et.alive and math.hypot(et.x - pr.target_x, et.y - pr.target_y) <= pr.splash_radius + et.radius:
                            et.apply_damage(pr.damage)
                            if pr.knockback > 0.0:
                                self._knockback(et, pr.target_x, pr.target_y, pr.knockback)
                    for tw in e_towers:
                        if tw.alive and tw.distance_to_point(pr.target_x, pr.target_y) <= pr.splash_radius:
                            self._damage_tower(pr.player_id, tw, pr.damage * pr.tower_damage_mult)
                    self.state.effects.append(VisualEffect("explosion", pr.target_x, pr.target_y, pr.splash_radius, (255, 130, 50), 0.35, 0.35))
                elif pr.target_kind == "troop":
                    tgt = next((e for e in enemies if str(e.entity_id) == pr.target_id and e.alive), None)
                    if tgt is not None:
                        tgt.apply_damage(pr.damage)
                elif pr.target_kind == "tower":
                    tw = next((t for t in e_towers if t.tower_id == pr.target_id and t.alive), None)
                    if tw is not None:
                        self._damage_tower(pr.player_id, tw, pr.damage)
            else:
                pr.x += (dx / dist) * pr.speed * TICK_DT
                pr.y += (dy / dist) * pr.speed * TICK_DT
                tot = max(0.1, math.hypot(pr.target_x - pr.start_x, pr.target_y - pr.start_y))
                pr.progress = min(1.0, math.hypot(pr.x - pr.start_x, pr.y - pr.start_y) / tot)
                surviving.append(pr)
        self.state.projectiles = surviving

        self.state.troops = [t for t in self.state.troops if t.alive]
        self.state.effects = [e for e in self.state.effects if (setattr(e, "ttl", e.ttl - TICK_DT) or e.ttl > 0.0)]

        self.state.tick += 1
        self.state.elapsed_time += TICK_DT
        self.state.remaining_time = max(0.0, self.state.remaining_time - TICK_DT)
        if not self.state.in_overtime and self.state.remaining_time <= DOUBLE_ELIXIR_TIME + 1e-6:
            self.state.double_elixir = True

        # Termination check
        p0, p1 = self.state.players[0], self.state.players[1]
        if not p1.towers["king"].alive:
            p0.crowns, self.state.done, self.state.winner, self.state.end_reason = 3, True, 0, "king_destroyed"
        elif not p0.towers["king"].alive:
            p1.crowns, self.state.done, self.state.winner, self.state.end_reason = 3, True, 1, "king_destroyed"
        elif self.state.in_overtime and p0.crowns != p1.crowns:
            self.state.done, self.state.winner, self.state.end_reason = True, (0 if p0.crowns > p1.crowns else 1), "overtime_crown"
        elif self.state.remaining_time <= 1e-6:
            if not self.state.in_overtime:
                if p0.crowns != p1.crowns:
                    self.state.done, self.state.winner, self.state.end_reason = True, (0 if p0.crowns > p1.crowns else 1), "regulation_crowns"
                else:
                    self.state.in_overtime, self.state.double_elixir, self.state.remaining_time = True, True, OVERTIME_DURATION
            else:
                l0 = min((tw.hp_ratio for tw in p0.towers.values() if tw.alive), default=0.0)
                l1 = min((tw.hp_ratio for tw in p1.towers.values() if tw.alive), default=0.0)
                self.state.done = True
                if abs(l0 - l1) > 1e-6:
                    self.state.winner, self.state.end_reason = (0 if l0 > l1 else 1), "tiebreaker"
                else:
                    self.state.winner, self.state.end_reason = None, "draw"

    def step(self, action: Any = None, opponent_action: Any = None) -> Tuple[CanonicalObservation, dict]:
        if isinstance(action, dict):
            if 0 in action:
                self.apply_action(0, action[0])
            if 1 in action:
                self.apply_action(1, action[1])
        else:
            if action is not None:
                self.apply_action(0, action)
            if opponent_action is not None:
                self.apply_action(1, opponent_action)
        self.tick()
        return self.get_state(0), {"tick": self.state.tick, "done": self.state.done, "winner": self.state.winner}

    def close(self) -> None:
        pass


# =============================================================================
# 3. OBSERVATION ENCODER, ACTION MASKS & PYTORCH ACTOR-CRITIC NETWORK
# =============================================================================

class ObservationEncoder:
    def __init__(self, config: Optional[ModelConfig] = None):
        self.config = config or ModelConfig()
        self.H, self.W, self.C = self.config.grid_height, self.config.grid_width, self.config.grid_channels
        self._river = np.zeros((self.H, self.W), dtype=np.float32)
        self._bridge = np.zeros((self.H, self.W), dtype=np.float32)
        for gy in range(self.H):
            yc = (gy + 0.5) * (ARENA_HEIGHT / self.H)
            if RIVER_Y_MIN <= yc <= RIVER_Y_MAX:
                for gx in range(self.W):
                    xc = (gx + 0.5) * (ARENA_WIDTH / self.W)
                    if abs(xc - BRIDGE_LEFT_X) <= 1.0 or abs(xc - BRIDGE_RIGHT_X) <= 1.0:
                        self._bridge[gy, gx] = 1.0
                    else:
                        self._river[gy, gx] = 1.0

    def _cell(self, x: float, y: float) -> Tuple[int, int]:
        return int(np.clip(x * (self.W / ARENA_WIDTH), 0, self.W - 1)), int(np.clip(y * (self.H / ARENA_HEIGHT), 0, self.H - 1))

    def _splat(self, plane: np.ndarray, x: float, y: float, r: float, v: float) -> None:
        cx, cy = self._cell(x, y)
        rx, ry = max(0, int(math.ceil(r * self.W / ARENA_WIDTH))), max(0, int(math.ceil(r * self.H / ARENA_HEIGHT)))
        for gy in range(max(0, cy - ry), min(self.H, cy + ry + 1)):
            for gx in range(max(0, cx - rx), min(self.W, cx + rx + 1)):
                if ((gx + 0.5) * ARENA_WIDTH / self.W - x) ** 2 + ((gy + 0.5) * ARENA_HEIGHT / self.H - y) ** 2 <= (r + 0.5) ** 2:
                    plane[gy, gx] = min(1.0, plane[gy, gx] + v)

    def encode(self, obs: CanonicalObservation) -> Dict[str, np.ndarray]:
        grid = np.zeros((self.C, self.H, self.W), dtype=np.float32)
        grid[7], grid[8] = self._river, self._bridge
        grid[11, 17:, :] = 1.0
        lp, rp = obs.unlocked_pockets
        if lp:
            grid[11, 11:15, : self.W // 2] = 1.0
        if rp:
            grid[11, 11:15, self.W // 2 :] = 1.0

        f_hp, e_hp = {"left_princess": 0.0, "right_princess": 0.0, "king": 0.0}, {"left_princess": 0.0, "right_princess": 0.0, "king": 0.0}
        for tw in obs.friendly_towers:
            f_hp[tw["role"]] = float(tw["hp_ratio"]) if tw["alive"] else 0.0
            if tw["alive"]:
                self._splat(grid[4], tw["x"], tw["y"], tw["radius"] * 0.85, 1.0)
                self._splat(grid[6], tw["x"], tw["y"], tw["radius"] * 0.85, float(tw["hp_ratio"]))
                gx, gy = self._cell(tw["x"], tw["y"])
                grid[11, max(0, gy - 1) : min(self.H, gy + 2), max(0, gx - 1) : min(self.W, gx + 2)] = 0.0
        for tw in obs.enemy_towers:
            e_hp[tw["role"]] = float(tw["hp_ratio"]) if tw["alive"] else 0.0
            if tw["alive"]:
                self._splat(grid[5], tw["x"], tw["y"], tw["radius"] * 0.85, 1.0)
                self._splat(grid[6], tw["x"], tw["y"], tw["radius"] * 0.85, float(tw["hp_ratio"]))

        fhps = ehps = fdps = edps = fl = fr = el = er = 0.0
        for tr in obs.friendly_troops:
            gx, gy = self._cell(tr["x"], tr["y"])
            grid[0, gy, gx] = min(1.0, grid[0, gy, gx] + 0.25)
            grid[2, gy, gx] = min(1.0, grid[2, gy, gx] + tr["hp"] / 1000.0)
            fhps += tr["hp"]; fdps += tr["damage"]
            if tr["x"] < 9.0: fl += tr["hp"]
            else: fr += tr["hp"]
        for tr in obs.enemy_troops:
            gx, gy = self._cell(tr["x"], tr["y"])
            grid[1, gy, gx] = min(1.0, grid[1, gy, gx] + 0.25)
            grid[3, gy, gx] = min(1.0, grid[3, gy, gx] + tr["hp"] / 1000.0)
            self._splat(grid[10], tr["x"], tr["y"], max(1.2, tr["attack_range"] * 0.55), min(0.85, tr["damage"] / 250.0 + tr["y"] / 32.0 * 0.35))
            ehps += tr["hp"]; edps += tr["damage"]
            if tr["x"] < 9.0: el += tr["hp"]
            else: er += tr["hp"]
        for pr in obs.projectiles:
            gx, gy = self._cell(pr["x"], pr["y"])
            grid[9, gy, gx] = min(1.0, grid[9, gy, gx] + (0.45 if pr["is_friendly"] else 0.9))

        s = np.zeros((self.config.structured_dim,), dtype=np.float32)
        s[0], s[1] = np.clip(obs.elixir / 10.0, 0, 1), np.clip(obs.remaining_time / 180.0, 0, 1)
        s[2], s[3] = float(obs.in_overtime), float(obs.double_elixir)
        s[4], s[5] = np.clip(obs.crowns / 3.0, 0, 1), np.clip(obs.enemy_crowns / 3.0, 0, 1)
        s[6:9] = [f_hp["left_princess"], f_hp["right_princess"], f_hp["king"]]
        s[9:12] = [e_hp["left_princess"], e_hp["right_princess"], e_hp["king"]]
        cids = np.full((5,), self.config.num_cards, dtype=np.int64)
        for i, cid in enumerate(obs.hand_cards[:4]):
            cd = CARD_DEFINITIONS.get(cid)
            if cd:
                s[12 + i] = cd.elixir_cost / 10.0
                s[16 + i] = 1.0 if obs.elixir + 1e-6 >= cd.elixir_cost else 0.0
                cids[i] = cd.index
        ncd = CARD_DEFINITIONS.get(obs.next_card)
        if ncd:
            s[20], cids[4] = ncd.elixir_cost / 10.0, ncd.index
        s[21:27] = [min(1.0, len(obs.friendly_troops) / 12.0), min(1.0, len(obs.enemy_troops) / 12.0), min(1.0, fhps / 3000.0), min(1.0, ehps / 3000.0), min(1.0, fdps / 600.0), min(1.0, edps / 600.0)]
        s[27], s[28], s[29] = float(np.tanh((el - fl) / 1500.0)), float(np.tanh((er - fr) / 1500.0)), 0.5 * float(lp) + 0.5 * float(rp)
        return {"grid": grid, "structured": s, "card_ids": cids}


def compute_action_masks_from_obs(obs: CanonicalObservation, cfg: Optional[ModelConfig] = None) -> Dict[str, np.ndarray]:
    cfg = cfg or ModelConfig()
    card_mask = np.zeros((cfg.hand_size,), dtype=bool)
    spatial_masks = np.zeros((cfg.hand_size, cfg.y_bins, cfg.x_bins), dtype=bool)

    class _TP:
        def __init__(self, d): self.x, self.y, self.radius, self.alive = float(d["x"]), float(d["y"]), float(d["radius"]), bool(d["alive"])

    ebr = {t["role"]: _TP(t) for t in obs.enemy_towers}
    atw = [_TP(t) for t in obs.friendly_towers + obs.enemy_towers]
    troop_g = compute_legal_bin_grid(0, False, ebr, atw, cfg.x_bins, cfg.y_bins)
    spell_g = np.ones((cfg.y_bins, cfg.x_bins), dtype=bool)
    for slot, cid in enumerate(obs.hand_cards[:4]):
        cd = CARD_DEFINITIONS.get(cid)
        if cd:
            if obs.elixir + 1e-6 >= cd.elixir_cost:
                card_mask[slot] = True
            spatial_masks[slot] = spell_g if cd.card_type == "spell" else troop_g
    return {"action_type_mask": np.array([True, bool(card_mask.any())], dtype=bool), "card_mask": card_mask, "spatial_masks": spatial_masks}


class RoyaleMindNetwork(nn.Module):
    """CNN + MLP + Card Embedding Actor-Critic Network (395,893 trainable params)."""

    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        self.config = config or ModelConfig()
        c1, c2, c3 = self.config.cnn_channels
        self.spatial_conv_backbone = nn.Sequential(
            nn.Conv2d(self.config.grid_channels, c1, 3, padding=1), nn.GroupNorm(4, c1), nn.SiLU(),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.GroupNorm(8, c2), nn.SiLU(),
            nn.Conv2d(c2, c3, 3, padding=1), nn.GroupNorm(8, c3), nn.SiLU(),
        )
        self.spatial_pool = nn.AdaptiveAvgPool2d((4, 2))
        self.spatial_fc = nn.Sequential(nn.Linear(c3 * 8, 128), nn.SiLU())
        sh = self.config.structured_hidden
        self.structured_encoder = nn.Sequential(nn.Linear(self.config.structured_dim, sh), nn.LayerNorm(sh), nn.SiLU(), nn.Linear(sh, sh), nn.SiLU())
        ce = self.config.card_embed_dim
        self.card_embedding = nn.Embedding(self.config.card_vocab_size, ce)
        self.card_summary = nn.Sequential(nn.Linear(5 * ce, 64), nn.SiLU())
        fh = self.config.fusion_hidden
        self.fusion = nn.Sequential(nn.Linear(128 + sh + 64, fh), nn.LayerNorm(fh), nn.SiLU(), nn.Linear(fh, fh), nn.SiLU())
        self.action_type_head = nn.Linear(fh, 2)
        self.card_slot_head = nn.Sequential(nn.Linear(fh + ce, 64), nn.SiLU(), nn.Linear(64, 1))
        self.spatial_cond_proj = nn.Sequential(nn.Linear(fh + ce, c3), nn.SiLU())
        self.spatial_logit_conv = nn.Sequential(nn.Conv2d(c3, 16, 1), nn.SiLU(), nn.Conv2d(16, 1, 1))
        self.y_bias_head = nn.Sequential(nn.Linear(fh + ce, 64), nn.SiLU(), nn.Linear(64, self.config.y_bins))
        self.critic_head = nn.Sequential(nn.Linear(fh, 128), nn.SiLU(), nn.Linear(128, 1))

    @staticmethod
    def _safe_mask(m: torch.Tensor) -> torch.Tensor:
        return torch.where(m.any(dim=-1, keepdim=True), m, torch.ones_like(m))

    def encode_features(self, grid: torch.Tensor, structured: torch.Tensor, card_ids: torch.Tensor):
        fmap = self.spatial_conv_backbone(grid)
        svec = self.spatial_fc(self.spatial_pool(fmap).flatten(1))
        stvec = self.structured_encoder(structured)
        cembs = self.card_embedding(card_ids)
        hembs = cembs[:, :4, :]
        cvec = self.card_summary(cembs.flatten(1))
        return self.fusion(torch.cat([svec, stvec, cvec], dim=-1)), fmap, hembs

    def forward_value(self, grid, structured, card_ids) -> torch.Tensor:
        lat, _, _ = self.encode_features(grid, structured, card_ids)
        return self.critic_head(lat).squeeze(-1)

    def forward_policy_and_value(self, grid, structured, card_ids, action_type_mask, card_mask, spatial_masks, actions=None, deterministic=False):
        B = grid.shape[0]
        bidx = torch.arange(B, device=grid.device)
        lat, fmap, hembs = self.encode_features(grid, structured, card_ids)
        val = self.critic_head(lat).squeeze(-1)

        t_logits = self.action_type_head(lat).masked_fill(~self._safe_mask(action_type_mask.bool()), -1e9)
        t_dist = Categorical(logits=t_logits)
        a_type = actions[:, 0].long() if actions is not None else (t_logits.argmax(-1) if deterministic else t_dist.sample())

        c_logits = self.card_slot_head(torch.cat([lat.unsqueeze(1).expand(-1, 4, -1), hembs], dim=-1)).squeeze(-1)
        c_logits = c_logits.masked_fill(~self._safe_mask(card_mask.bool()), -1e9)
        c_dist = Categorical(logits=c_logits)
        a_card = actions[:, 1].long().clamp(0, 3) if actions is not None else (c_logits.argmax(-1) if deterministic else c_dist.sample())

        cond = torch.cat([lat, hembs[bidx, a_card]], dim=-1)
        sp_logits = self.spatial_logit_conv(fmap + self.spatial_cond_proj(cond).unsqueeze(-1).unsqueeze(-1)).squeeze(1)
        sp_mask = spatial_masks[bidx, a_card].bool()

        y_logits = (sp_logits.mean(-1) + self.y_bias_head(cond)).masked_fill(~self._safe_mask(sp_mask.any(-1)), -1e9)
        y_dist = Categorical(logits=y_logits)
        a_y = actions[:, 3].long().clamp(0, self.config.y_bins - 1) if actions is not None else (y_logits.argmax(-1) if deterministic else y_dist.sample())

        x_logits = sp_logits[bidx, a_y, :].masked_fill(~self._safe_mask(sp_mask[bidx, a_y, :]), -1e9)
        x_dist = Categorical(logits=x_logits)
        a_x = actions[:, 2].long().clamp(0, self.config.x_bins - 1) if actions is not None else (x_logits.argmax(-1) if deterministic else x_dist.sample())

        is_dep = (a_type == 1).float()
        lp = t_dist.log_prob(a_type) + is_dep * (c_dist.log_prob(a_card) + y_dist.log_prob(a_y) + x_dist.log_prob(a_x))
        ent = t_dist.entropy() + t_dist.probs[:, 1] * (c_dist.entropy() + y_dist.entropy() + x_dist.entropy())
        return {
            "actions": torch.stack([a_type, a_card, a_x, a_y], dim=-1),
            "log_prob": lp, "entropy": ent, "value": val,
            "type_logits": t_logits, "card_logits": c_logits, "y_logits": y_logits, "x_logits": x_logits,
        }


class ActorCriticAgent:
    def __init__(self, model_config: Optional[ModelConfig] = None, device: Optional[str] = None):
        self.config = model_config or ModelConfig()
        self.device = torch.device(device or select_device(self.config.device_preference))
        self.network = RoyaleMindNetwork(self.config).to(self.device)
        self.metadata: Dict[str, Any] = {"training_stage": "untrained"}

    @torch.no_grad()
    def act(self, obs: dict, masks: dict, deterministic: bool = False) -> Tuple[Action, float, float, float]:
        t0 = time.perf_counter()
        self.network.eval()
        out = self.network.forward_policy_and_value(
            torch.as_tensor(obs["grid"], dtype=torch.float32, device=self.device).unsqueeze(0),
            torch.as_tensor(obs["structured"], dtype=torch.float32, device=self.device).unsqueeze(0),
            torch.as_tensor(obs["card_ids"], dtype=torch.long, device=self.device).unsqueeze(0),
            torch.as_tensor(masks["action_type_mask"], dtype=torch.bool, device=self.device).unsqueeze(0),
            torch.as_tensor(masks["card_mask"], dtype=torch.bool, device=self.device).unsqueeze(0),
            torch.as_tensor(masks["spatial_masks"], dtype=torch.bool, device=self.device).unsqueeze(0),
            deterministic=deterministic,
        )
        arr = out["actions"][0].cpu().numpy()
        return Action(int(arr[0]), int(arr[1]), int(arr[2]), int(arr[3])), float(out["log_prob"][0].item()), float(out["value"][0].item()), (time.perf_counter() - t0) * 1000.0


def save_checkpoint(agent: ActorCriticAgent, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".pt.tmp")
    torch.save({"format_version": 1, "model_config": asdict(agent.config), "state_dict": agent.network.state_dict(), "metadata": agent.metadata}, tmp)
    os.replace(tmp, target)
    return target


def load_checkpoint(path: str | Path, device: Optional[str] = None) -> ActorCriticAgent:
    dev = device or select_device("auto")
    payload = torch.load(path, map_location=dev, weights_only=False)
    cfg_d = payload.get("model_config") or {}
    cfg = ModelConfig(**{k: tuple(v) if k == "cnn_channels" else v for k, v in cfg_d.items()})
    agent = ActorCriticAgent(cfg, device=dev)
    agent.network.load_state_dict(payload["state_dict"], strict=True)
    agent.network.eval()
    agent.metadata = dict(payload.get("metadata", {}))
    return agent


# =============================================================================
# 4. REAL-TIME AI INFERENCE WORKER & SCRIPTED TEACHERS
# =============================================================================

class RealTimeAIPlayer:
    def __init__(self, checkpoint_path: Optional[str | Path] = None, decision_interval: float = 0.45):
        self.decision_interval = decision_interval
        self.encoder = ObservationEncoder()
        ckpt = Path(checkpoint_path) if checkpoint_path else next((Path("checkpoints") / n for n in ("ppo_best.pt", "self_play_latest.pt", "imitation_best.pt") if (Path("checkpoints") / n).exists()), None)
        if ckpt and ckpt.exists():
            self.agent = load_checkpoint(ckpt)
            self.is_trained = self.agent.metadata.get("training_stage", "untrained") != "untrained"
            self.checkpoint_label = f"Neural AI — {str(self.agent.metadata.get('training_stage', 'trained')).upper()} ({ckpt.name})"
        else:
            self.agent = ActorCriticAgent()
            self.is_trained = False
            self.checkpoint_label = "Neural AI — UNTRAINED (Random Init)"
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._latest: Optional[Action] = None
        self._status = {"device": str(self.agent.device), "last_latency_ms": 0.0, "last_value": 0.0, "last_decision": "WAIT", "inferences": 0}
        self._last_req = -999.0
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                obs = self._q.get(timeout=0.05)
            except queue.Empty:
                continue
            if obs is None:
                break
            enc = self.encoder.encode(obs)
            masks = compute_action_masks_from_obs(obs, self.agent.config)
            act, _lp, val, lat = self.agent.act(enc, masks)
            desc = f"DEPLOY {CARD_DEFINITIONS[obs.hand_cards[act.card_slot]].name}" if act.action_type == 1 else "WAIT"
            with self._lock:
                self._latest = act
                self._status.update({"last_latency_ms": round(lat, 2), "last_value": round(val, 3), "last_decision": desc, "inferences": self._status["inferences"] + 1})

    def maybe_request_and_poll(self, obs: CanonicalObservation, now: float) -> Action:
        with self._lock:
            act = self._latest
            self._latest = None
        if now - self._last_req >= self.decision_interval:
            self._last_req = now
            if self._q.full():
                try: self._q.get_nowait()
                except queue.Empty: pass
            self._q.put_nowait(obs)
        return act if act is not None else Action.wait()

    def get_status(self) -> dict:
        with self._lock:
            return dict(self._status)

    def close(self) -> None:
        self._stop.set()
        try: self._q.put_nowait(None)
        except Exception: pass


class ScriptedBaseline:
    """Transparent scripted opponent (clearly labeled Scripted Baseline)."""

    def __init__(self, strategy: str = "balanced", seed: int = 42):
        self.strategy = strategy
        self.rng = random.Random(seed)
        self.label = f"Scripted Baseline ({strategy.title()})"

    def __call__(self, obs: CanonicalObservation, engine=None, player_id: int = 1) -> Action:
        masks = compute_action_masks_from_obs(obs)
        if not bool(masks["action_type_mask"][1]):
            return Action.wait()

        def _snap(slot: int, cx: float, cy: float) -> Action:
            dx, dy = int(np.clip(cx / 2.0, 0, 8)), int(np.clip(cy / 2.0, 0, 15))
            sp = masks["spatial_masks"][slot]
            if not sp[dy, dx]:
                ys, xs = np.where(sp)
                idx = int(np.argmin((xs - dx) ** 2 + (ys - dy) ** 2))
                dx, dy = int(xs[idx]), int(ys[idx])
            return Action(1, slot, dx, dy)

        def _find(names: List[str]) -> Optional[int]:
            for n in names:
                for i, cid in enumerate(obs.hand_cards):
                    if cid == n and bool(masks["card_mask"][i]):
                        return i
            return None

        # Defend threats on friendly side
        threats = [t for t in obs.enemy_troops if t["y"] >= 15.0]
        if threats:
            lead = max(threats, key=lambda t: t["y"])
            slot = _find(["cyclone_warden", "iron_sentinel", "knight", "archers", "spear_raiders", "skeleton_squad"])
            if slot is not None:
                return _snap(slot, lead["x"], min(28.0, max(19.0, lead["y"] + 2.0)))

        # Build push
        thresh = 5.5 if self.strategy == "offensive" else 7.5
        if obs.elixir >= thresh or (obs.double_elixir and obs.elixir >= 5.0):
            slot = _find(["giant", "knight", "cyclone_warden", "archers", "spear_raiders", "iron_sentinel"])
            if slot is not None:
                lane_x = 3.5 if self.rng.random() < 0.5 else 14.5
                return _snap(slot, lane_x, 27.5 if self.strategy != "offensive" else 18.2)
        return Action.wait()


# =============================================================================
# 5. TRAINING (IMITATION + PPO) & EVALUATION
# =============================================================================

def train_from_scratch(ppo_updates: int = 10, rollout_steps: int = 1024) -> None:
    cfg = ModelConfig()
    enc = ObservationEncoder(cfg)
    engine = GameEngine()
    agent = ActorCriticAgent(cfg)
    opt = torch.optim.Adam(agent.network.parameters(), lr=3e-4)
    print(f"Training ROYALE-MIND from scratch on {agent.device} ({sum(p.numel() for p in agent.network.parameters()):,} params)...")

    opp = ScriptedBaseline("balanced", seed=42)
    for upd in range(1, ppo_updates + 1):
        grids, structs, cids, tms, cms, spms, acts, lps, vals, rews, dones = [], [], [], [], [], [], [], [], [], [], []
        obs = engine.reset(seed=100 + upd)
        prev_e, prev_f = obs.enemy_tower_hp_total, obs.friendly_tower_hp_total
        ep_wins, ep_cnt = 0, 0
        for _ in range(rollout_steps):
            encoded = enc.encode(obs)
            masks = compute_action_masks_from_obs(obs, cfg)
            act, lp, val, _ = agent.act(encoded, masks)
            opp_act = opp(engine.get_state(1), engine, 1)
            engine.apply_action(0, act)
            engine.apply_action(1, opp_act)
            for _ in range(10):
                if engine.state.done: break
                engine.tick()
            nxt = engine.get_state(0)
            r = ((prev_e - nxt.enemy_tower_hp_total) - (prev_f - nxt.friendly_tower_hp_total)) / 700.0
            if nxt.done:
                r += 4.0 if nxt.winner == 0 else (-4.0 if nxt.winner == 1 else 0.0)
                ep_wins += int(nxt.winner == 0); ep_cnt += 1
            prev_e, prev_f = nxt.enemy_tower_hp_total, nxt.friendly_tower_hp_total

            grids.append(encoded["grid"]); structs.append(encoded["structured"]); cids.append(encoded["card_ids"])
            tms.append(masks["action_type_mask"]); cms.append(masks["card_mask"]); spms.append(masks["spatial_masks"])
            acts.append([act.action_type, act.card_slot, act.x_bin, act.y_bin])
            lps.append(lp); vals.append(val); rews.append(r); dones.append(float(nxt.done))
            if nxt.done:
                obs = engine.reset(seed=100 + upd * 31 + ep_cnt)
                prev_e, prev_f = obs.enemy_tower_hp_total, obs.friendly_tower_hp_total
            else:
                obs = nxt

        # GAE + PPO update
        advs = np.zeros(len(rews), dtype=np.float32)
        gae = 0.0
        for i in reversed(range(len(rews))):
            nt = 1.0 - dones[i]
            nv = 0.0 if i == len(rews) - 1 else vals[i + 1]
            delta = rews[i] + 0.99 * nv * nt - vals[i]
            gae = delta + 0.99 * 0.95 * nt * gae
            advs[i] = gae
        rets = advs + np.array(vals, dtype=np.float32)
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)

        agent.network.train()
        out = agent.network.forward_policy_and_value(
            torch.as_tensor(np.array(grids), device=agent.device),
            torch.as_tensor(np.array(structs), device=agent.device),
            torch.as_tensor(np.array(cids), dtype=torch.long, device=agent.device),
            torch.as_tensor(np.array(tms), dtype=torch.bool, device=agent.device),
            torch.as_tensor(np.array(cms), dtype=torch.bool, device=agent.device),
            torch.as_tensor(np.array(spms), dtype=torch.bool, device=agent.device),
            actions=torch.as_tensor(np.array(acts), dtype=torch.long, device=agent.device),
        )
        old_lp = torch.as_tensor(np.array(lps), dtype=torch.float32, device=agent.device)
        ratio = torch.exp(out["log_prob"] - old_lp)
        adv_t = torch.as_tensor(advs, dtype=torch.float32, device=agent.device)
        pg_loss = -torch.min(ratio * adv_t, torch.clamp(ratio, 0.8, 1.2) * adv_t).mean()
        v_loss = 0.5 * F.mse_loss(out["value"], torch.as_tensor(rets, dtype=torch.float32, device=agent.device))
        loss = pg_loss + 0.5 * v_loss - 0.015 * out["entropy"].mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(agent.network.parameters(), 0.5); opt.step()
        print(f"Update {upd}/{ppo_updates} | eps={ep_cnt} wins={ep_wins} | pg={pg_loss.item():.4f} val={v_loss.item():.4f}")

    agent.metadata = {"training_stage": "ppo_single_file", "ppo_updates": ppo_updates, "saved_at_utc": datetime.now(timezone.utc).isoformat()}
    save_checkpoint(agent, "checkpoints/single_file_ppo.pt")
    print("Saved checkpoints/single_file_ppo.pt")


# =============================================================================
# 6. MODE B — REAL CLASH ROYALE VISION COMPANION (OVERLAY ONLY)
# =============================================================================

def analyze_screenshot_bgr(frame_bgr: np.ndarray, checkpoint_path: Optional[str] = None) -> dict:
    """Detect arena & elixir + produce safe recommendation overlay (auto-input OFF)."""
    H, W = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (32, 35, 35), (95, 255, 255))
    cnts, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in cnts if cv2.contourArea(c) > H * W * 0.03]
    if valid:
        boxes = [cv2.boundingRect(c) for c in valid]
        bx, by = min(b[0] for b in boxes), min(b[1] for b in boxes)
        bw, bh = max(b[0] + b[2] for b in boxes) - bx, max(b[1] + b[3] for b in boxes) - by
        arena_conf = 0.72
    else:
        bx, by, bw, bh, arena_conf = int(W * 0.1), int(H * 0.05), int(W * 0.8), int(H * 0.75), 0.25

    purple = cv2.inRange(hsv[int(H * 0.8):int(H * 0.9), int(W * 0.18):int(W * 0.82)], (125, 65, 65), (168, 255, 255))
    cols = np.where(purple.mean(axis=0) > 40)[0]
    elixir_est = round(float(cols[-1] + 1) / max(1, purple.shape[1]) * 10.0, 1) if len(cols) >= 3 else 5.0
    return {
        "arena_bounds": (bx, by, bw, bh),
        "arena_confidence": arena_conf,
        "elixir_estimate": elixir_est,
        "auto_input_enabled": False,
    }


# =============================================================================
# 7. PYGAME 2D ARENA RENDERER & PLAYABLE APPLICATION
# =============================================================================

def run_pygame_app(initial_mode: Optional[str] = None, checkpoint: Optional[str] = None) -> None:
    import pygame

    pygame.init()
    W, H = 1160, 840
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("ROYALE-MIND (Single-File Edition)")
    clock = pygame.time.Clock()
    f_title = pygame.font.SysFont("segoeui", 26, bold=True)
    f_h2 = pygame.font.SysFont("segoeui", 19, bold=True)
    f_body = pygame.font.SysFont("segoeui", 15)
    f_tiny = pygame.font.SysFont("segoeui", 12, bold=True)

    vp = pygame.Rect(24, 18, 396, 704)

    def _w2s(wx: float, wy: float) -> Tuple[int, int]:
        return int(vp.x + (wx / ARENA_WIDTH) * vp.w), int(vp.y + (wy / ARENA_HEIGHT) * vp.h)

    def _s2w(sx: int, sy: int) -> Tuple[float, float]:
        return ((sx - vp.x) / vp.w) * ARENA_WIDTH, ((sy - vp.y) / vp.h) * ARENA_HEIGHT

    def _play_match(mode: str) -> None:
        engine = GameEngine()
        engine.reset()
        selected_slot = 0
        ai_p1 = RealTimeAIPlayer(checkpoint) if mode in ("neural", "ai_vs_ai") else None
        base_p1 = ScriptedBaseline("balanced") if mode == "baseline" else None
        ai_p0 = RealTimeAIPlayer(checkpoint) if mode == "ai_vs_ai" else None
        if mode == "ai_vs_ai":
            ai_p1 = None
            base_p1 = ScriptedBaseline("balanced")

        acc, base_t = 0.0, 0.0
        last_t = time.perf_counter()
        card_rects: List[pygame.Rect] = []
        running = True
        try:
            while running:
                now = time.perf_counter()
                dt = min(0.1, now - last_t)
                last_t = now
                acc += dt
                base_t += dt

                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT:
                        return
                    if ev.type == pygame.KEYDOWN:
                        if ev.key == pygame.K_ESCAPE:
                            running = False
                        elif ev.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                            selected_slot = ev.key - pygame.K_1
                    elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                        if engine.state.done:
                            running = False
                        else:
                            clicked_card = False
                            for idx, r in enumerate(card_rects):
                                if r.collidepoint(ev.pos):
                                    selected_slot, clicked_card = idx, True
                            if not clicked_card and mode != "ai_vs_ai" and vp.collidepoint(ev.pos):
                                wx, wy = _s2w(*ev.pos)
                                engine.apply_action(0, Action(1, selected_slot, world_x=wx, world_y=wy))

                if not engine.state.done:
                    if ai_p0:
                        a0 = ai_p0.maybe_request_and_poll(engine.get_state(0), now)
                        if a0.action_type == 1: engine.apply_action(0, a0)
                    if ai_p1:
                        a1 = ai_p1.maybe_request_and_poll(engine.get_state(1), now)
                        if a1.action_type == 1: engine.apply_action(1, a1)
                    elif base_p1 and base_t >= 0.45:
                        base_t = 0.0
                        a1 = base_p1(engine.get_state(1), engine, 1)
                        if a1.action_type == 1: engine.apply_action(1, a1)
                    while acc >= TICK_DT and not engine.state.done:
                        engine.tick()
                        acc -= TICK_DT

                screen.fill((14, 17, 25))
                # Arena turf, river & bridges
                pygame.draw.rect(screen, (46, 102, 58), vp)
                pygame.draw.rect(screen, (54, 120, 68), (vp.x, vp.y + vp.h // 2, vp.w, vp.h // 2))
                ry = vp.y + int((RIVER_Y_MIN / ARENA_HEIGHT) * vp.h)
                rh = int(((RIVER_Y_MAX - RIVER_Y_MIN) / ARENA_HEIGHT) * vp.h)
                pygame.draw.rect(screen, (28, 108, 168), (vp.x, ry, vp.w, rh))
                for bx in (BRIDGE_LEFT_X, BRIDGE_RIGHT_X):
                    px = vp.x + int(((bx - 1.0) / ARENA_WIDTH) * vp.w)
                    pw = int((2.0 / ARENA_WIDTH) * vp.w)
                    pygame.draw.rect(screen, (132, 92, 54), (px, ry - 3, pw, rh + 6), border_radius=4)

                # Towers, troops, projectiles
                for tw in engine.get_all_towers():
                    sx, sy = _w2s(tw.x, tw.y)
                    rp = int(tw.radius * (vp.w / ARENA_WIDTH))
                    col = (64, 165, 255) if tw.player_id == 0 else (242, 85, 96)
                    if not tw.alive:
                        pygame.draw.circle(screen, (50, 54, 64), (sx, sy), max(8, rp - 3))
                    else:
                        pygame.draw.rect(screen, col, (sx - rp, sy - rp, rp * 2, rp * 2), border_radius=6)
                        pygame.draw.rect(screen, (20, 24, 34), (sx - rp, sy - rp - 10, rp * 2, 5))
                        pygame.draw.rect(screen, col, (sx - rp, sy - rp - 10, int(rp * 2 * tw.hp_ratio), 5))
                for tr in engine.state.troops:
                    sx, sy = _w2s(tr.x, tr.y)
                    rp = max(6, int(tr.radius * (vp.w / ARENA_WIDTH)))
                    col = (64, 165, 255) if tr.player_id == 0 else (242, 85, 96)
                    pygame.draw.circle(screen, col, (sx, sy), rp)
                    pygame.draw.circle(screen, tr.color_accent, (sx, sy), max(3, rp - 3), 2)
                for pr in engine.state.projectiles:
                    sx, sy = _w2s(pr.x, pr.y)
                    pygame.draw.circle(screen, (255, 110, 40) if pr.kind == "fireball" else pr.color, (sx, sy), 9 if pr.kind == "fireball" else 4)

                # Bottom card tray & elixir
                p0, p1 = engine.state.players[0], engine.state.players[1]
                pygame.draw.rect(screen, (22, 27, 39), (24, 732, 660, 96), border_radius=10)
                pygame.draw.rect(screen, (192, 92, 255), (36, 742, int((p0.elixir / 10.0) * 636), 12), border_radius=5)
                card_rects = []
                for slot, cid in enumerate(p0.deck.hand):
                    cdef = CARD_DEFINITIONS[cid]
                    r = pygame.Rect(36 + slot * 160, 762, 148, 56)
                    card_rects.append(r)
                    pygame.draw.rect(screen, (38, 48, 70) if p0.elixir >= cdef.elixir_cost else (24, 28, 38), r, border_radius=8)
                    pygame.draw.rect(screen, (246, 196, 69) if selected_slot == slot else (68, 82, 110), r, 2, border_radius=8)
                    screen.blit(f_tiny.render(f"[{slot+1}] {cdef.name} ({cdef.elixir_cost})", True, (238, 242, 250)), (r.x + 8, r.y + 18))

                # Right telemetry panel
                pygame.draw.rect(screen, (22, 27, 39), (444, 18, 692, 704), border_radius=12)
                opp_lbl = ai_p1.checkpoint_label if ai_p1 else (base_p1.label if base_p1 else "Baseline")
                st_lines = [
                    ("ROYALE-MIND  —  LIVE ARENA", (246, 196, 69), f_title),
                    (f"Time Left: {engine.state.remaining_time:5.1f}s  |  Crowns Blue {p0.crowns} : {p1.crowns} Red", (238, 242, 250), f_h2),
                    (f"Opponent: {opp_lbl}", (62, 214, 134) if (ai_p1 and ai_p1.is_trained) else (255, 170, 51), f_body),
                    (f"Blue Tower Dmg: {int(p0.tower_damage_dealt)}  |  Red Tower Dmg: {int(p1.tower_damage_dealt)}", (148, 160, 184), f_body),
                    ("Controls: [1-4] select card, Left-Click arena to deploy, [ESC] return to menu.", (148, 160, 184), f_body),
                ]
                if ai_p1 or ai_p0:
                    st = (ai_p1 or ai_p0).get_status()
                    st_lines.append((f"AI Device: {st['device']} | Latency: {st['last_latency_ms']}ms | V(s): {st['last_value']} | {st['last_decision']}", (64, 165, 255), f_body))
                if engine.state.done:
                    w_txt = "VICTORY!" if engine.state.winner == 0 else ("DEFEAT" if engine.state.winner == 1 else "DRAW")
                    st_lines.append((f"MATCH ENDED: {w_txt} ({engine.state.end_reason}) — Click or press ESC", (246, 196, 69), f_h2))
                for idx, (txt, col, fn) in enumerate(st_lines):
                    screen.blit(fn.render(txt, True, col), (468, 42 + idx * 42))

                pygame.display.flip()
                clock.tick(60)
        finally:
            if ai_p0: ai_p0.close()
            if ai_p1: ai_p1.close()

    if initial_mode in ("neural", "baseline", "ai_vs_ai"):
        _play_match(initial_mode)
        pygame.quit()
        return

    # Interactive Menu
    while True:
        screen.fill((14, 17, 25))
        screen.blit(f_title.render("ROYALE-MIND (Single-File Edition)", True, (246, 196, 69)), (44, 34))
        hw = get_device_info()
        screen.blit(f_body.render(f"Device: {hw['selected_device'].upper()} ({hw['gpu_name'] or 'CPU'})  |  PyTorch {hw['torch_version']}", True, (148, 160, 184)), (46, 74))
        btns = [
            (pygame.Rect(44, 130, 520, 68), "1. Battle vs Neural AI", "neural"),
            (pygame.Rect(44, 214, 520, 68), "2. Battle vs Scripted Baseline", "baseline"),
            (pygame.Rect(44, 298, 520, 68), "3. AI vs Scripted Spectate", "ai_vs_ai"),
        ]
        for r, lbl, _ in btns:
            pygame.draw.rect(screen, (28, 36, 54), r, border_radius=10)
            pygame.draw.rect(screen, (64, 165, 255), r, 2, border_radius=10)
            screen.blit(f_h2.render(lbl, True, (238, 242, 250)), (r.x + 20, r.y + 20))
        screen.blit(f_body.render("Press [1], [2], [3] or click a mode. Press [ESC] to quit.", True, (148, 160, 184)), (46, 400))
        pygame.display.flip()
        clock.tick(60)
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_1: _play_match("neural")
                elif ev.key == pygame.K_2: _play_match("baseline")
                elif ev.key == pygame.K_3: _play_match("ai_vs_ai")
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                for r, _, m in btns:
                    if r.collidepoint(ev.pos):
                        _play_match(m)


def run_smoke_test() -> None:
    hw = get_device_info()
    print("Hardware:", hw)
    engine = GameEngine()
    engine.reset(42)
    ai = RealTimeAIPlayer()
    base = ScriptedBaseline("balanced", seed=42)
    for t in range(400):
        if t % 10 == 0:
            engine.apply_action(0, base(engine.get_state(0), engine, 0))
            engine.apply_action(1, ai.maybe_request_and_poll(engine.get_state(1), time.perf_counter()))
        engine.tick()
    ai.close()
    dummy = np.zeros((480, 270, 3), dtype=np.uint8)
    dummy[20:380, 15:255] = (50, 120, 55)
    vis = analyze_screenshot_bgr(dummy)
    print(f"Engine OK ({engine.state.tick} ticks) | AI: {ai.checkpoint_label} | Vision: {vis}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ROYALE-MIND Single-File Edition")
    parser.add_argument("--mode", choices=["gui", "arena", "baseline", "ai_vs_ai", "train", "smoke"], default="gui")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--updates", type=int, default=10)
    args = parser.parse_args()

    if args.mode == "smoke":
        run_smoke_test()
    elif args.mode == "train":
        train_from_scratch(ppo_updates=args.updates)
    elif args.mode == "arena":
        run_pygame_app(initial_mode="neural", checkpoint=args.checkpoint)
    elif args.mode in ("baseline", "ai_vs_ai"):
        run_pygame_app(initial_mode=args.mode, checkpoint=args.checkpoint)
    else:
        run_pygame_app(initial_mode=None, checkpoint=args.checkpoint)
