"""Typed game state containers, action definitions, and player observation snapshots."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from config.game_config import ARENA_HEIGHT, MATCH_DURATION, START_ELIXIR
from game.cards import PlayerDeck
from game.towers import Tower
from game.troops import Troop


@dataclass(frozen=True)
class Action:
    """Factorized player action."""

    action_type: int = 0   # 0 = wait, 1 = deploy
    card_slot: int = 0     # 0..3 index into player's hand
    x_bin: int = 0         # 0..8 canonical X bin
    y_bin: int = 0         # 0..15 canonical Y bin
    # Optional exact continuous coordinates (in world space, used by human mouse click)
    world_x: Optional[float] = None
    world_y: Optional[float] = None

    @classmethod
    def wait(cls) -> "Action":
        return cls(action_type=0, card_slot=0, x_bin=0, y_bin=0)


@dataclass
class Projectile:
    """Ranged arrow, spear, tower bolt, or flying spell meteor."""

    proj_id: int
    player_id: int
    kind: str             # "arrow" | "spear" | "tower_bolt" | "fireball"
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
    total_dist: float = 1.0


@dataclass
class VisualEffect:
    """Short-lived impact ring / explosion / slash effect for Pygame & web renderer."""

    kind: str             # "explosion" | "cleave" | "hit" | "spawn"
    x: float
    y: float
    radius: float
    color: Tuple[int, int, int]
    ttl: float
    max_ttl: float


@dataclass
class PlayerState:
    """Per-player state in the match."""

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
    card_play_counts: Dict[str, int] = field(default_factory=dict)


@dataclass
class CanonicalObservation:
    """Standardized canonical state dictionary returned by GameEngine.get_state(player_id)."""

    player_id: int
    tick: int
    elapsed_time: float
    remaining_time: float
    in_overtime: bool
    double_elixir: bool
    done: bool
    winner: Optional[int]

    # Player economy & hand
    elixir: float
    hand_cards: List[str]
    next_card: str
    crowns: int
    enemy_crowns: int

    # Canonical entities (player_id is always at bottom y in [17, 32])
    friendly_towers: List[dict]
    enemy_towers: List[dict]
    friendly_troops: List[dict]
    enemy_troops: List[dict]
    projectiles: List[dict]
    unlocked_pockets: Tuple[bool, bool]

    # Match summary metrics
    friendly_tower_hp_total: float
    enemy_tower_hp_total: float
    elixir_spent: float
    elixir_wasted: float
    tower_damage_dealt: float


@dataclass
class MatchState:
    """Complete mutable world state for a single match."""

    tick: int = 0
    elapsed_time: float = 0.0
    remaining_time: float = MATCH_DURATION
    in_overtime: bool = False
    double_elixir: bool = False
    done: bool = False
    winner: Optional[int] = None  # 0, 1, or None for draw / ongoing
    end_reason: str = ""
    next_entity_id: int = 1
    next_proj_id: int = 1

    players: Dict[int, PlayerState] = field(default_factory=dict)
    troops: List[Troop] = field(default_factory=list)
    projectiles: List[Projectile] = field(default_factory=list)
    effects: List[VisualEffect] = field(default_factory=list)
    action_log: List[dict] = field(default_factory=list)
