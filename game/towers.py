"""Tower entity state and targeting logic."""

from dataclasses import dataclass
import math
from typing import Optional

from config.game_config import KING_TOWER_STATS, PRINCESS_TOWER_STATS


@dataclass
class Tower:
    """Represents a Princess Tower or King Tower on the battlefield."""

    tower_id: str
    player_id: int
    role: str            # "left_princess" | "right_princess" | "king"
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
        """Apply damage, awaken King tower on hit, and return actual HP lost."""
        if not self.alive or amount <= 0.0:
            return 0.0
        before = self.hp
        self.hp = max(0.0, self.hp - amount)
        if self.role == "king" and self.hp > 0.0:
            self.active = True
        return before - self.hp

    def distance_to_point(self, px: float, py: float) -> float:
        """Edge-adjusted distance from tower exterior to a point."""
        return max(0.0, math.hypot(px - self.x, py - self.y) - self.radius)

    @classmethod
    def create_princess(cls, player_id: int, role: str, x: float, y: float) -> "Tower":
        s = PRINCESS_TOWER_STATS
        return cls(
            tower_id=f"p{player_id}_{role}",
            player_id=player_id,
            role=role,
            x=x,
            y=y,
            max_hp=s["max_hp"],
            hp=s["max_hp"],
            damage=s["damage"],
            attack_interval=s["attack_interval"],
            attack_range=s["range"],
            projectile_speed=s["projectile_speed"],
            radius=s["radius"],
            active=True,
        )

    @classmethod
    def create_king(cls, player_id: int, x: float, y: float) -> "Tower":
        s = KING_TOWER_STATS
        return cls(
            tower_id=f"p{player_id}_king",
            player_id=player_id,
            role="king",
            x=x,
            y=y,
            max_hp=s["max_hp"],
            hp=s["max_hp"],
            damage=s["damage"],
            attack_interval=s["attack_interval"],
            attack_range=s["range"],
            projectile_speed=s["projectile_speed"],
            radius=s["radius"],
            active=False,  # Awakens when hit or when a friendly princess tower falls
        )
