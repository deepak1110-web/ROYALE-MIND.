"""Game rules, arena geometry, tower stats, and card collection definitions."""

from dataclasses import dataclass
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Simulation timing & match rules
# ---------------------------------------------------------------------------
TICK_DT: float = 0.05  # 20 Hz fixed physics step
TICKS_PER_SECOND: int = 20

MATCH_DURATION: float = 180.0       # 3 minutes regulation
DOUBLE_ELIXIR_TIME: float = 60.0    # Last 60s of regulation is 2x elixir
OVERTIME_DURATION: float = 60.0     # 1 minute sudden-death overtime (2x elixir)

MAX_ELIXIR: float = 10.0
START_ELIXIR: float = 5.0
ELIXIR_BASE_RATE: float = 1.0 / 2.8  # ~0.3571 elixir/sec (2.8s per elixir)

# ---------------------------------------------------------------------------
# Arena geometry (logical tiles: 18 wide x 32 tall)
# Player 0 (bottom / blue) owns y in (RIVER_Y_MAX, ARENA_HEIGHT]
# Player 1 (top / red) owns y in [0, RIVER_Y_MIN)
# ---------------------------------------------------------------------------
ARENA_WIDTH: float = 18.0
ARENA_HEIGHT: float = 32.0

RIVER_Y_MIN: float = 15.0
RIVER_Y_MAX: float = 17.0
RIVER_CENTER_Y: float = 16.0

BRIDGE_LEFT_X: float = 3.5
BRIDGE_RIGHT_X: float = 14.5
BRIDGE_WIDTH: float = 2.0  # spans [x - 1.0, x + 1.0]

LANE_LEFT_X: float = 3.5
LANE_RIGHT_X: float = 14.5
CENTER_X: float = 9.0

# Tower placements (world coordinates)
TOWER_POSITIONS: Dict[int, Dict[str, Tuple[float, float]]] = {
    0: {
        "left_princess": (3.5, 25.5),
        "right_princess": (14.5, 25.5),
        "king": (9.0, 29.5),
    },
    1: {
        "left_princess": (3.5, 6.5),
        "right_princess": (14.5, 6.5),
        "king": (9.0, 2.5),
    },
}

PRINCESS_TOWER_STATS: Dict[str, float] = {
    "max_hp": 1400.0,
    "damage": 50.0,
    "attack_interval": 0.8,
    "range": 7.5,
    "projectile_speed": 16.0,
    "radius": 1.25,
}

KING_TOWER_STATS: Dict[str, float] = {
    "max_hp": 2400.0,
    "damage": 65.0,
    "attack_interval": 1.0,
    "range": 7.0,
    "projectile_speed": 16.0,
    "radius": 1.65,
}

# ---------------------------------------------------------------------------
# Card & unit definitions (8 original ROYALE-MIND cards)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CardDef:
    """Immutable specification of a playable card."""

    card_id: str
    index: int
    name: str
    elixir_cost: int
    card_type: str               # "troop" | "spell"
    spawn_count: int
    hp: float
    damage: float
    attack_interval: float       # seconds between attacks
    attack_range: float          # tiles
    move_speed: float            # tiles / second
    sight_range: float           # aggro acquisition distance in tiles
    target_priority: str         # "ground" | "all" | "buildings" | "spell_area"
    splash_radius: float         # > 0 for AoE attacks or spells
    projectile_speed: float      # > 0 for ranged troops or flying spells
    tower_damage_mult: float     # e.g. 0.35 for spells
    knockback: float             # tiles pushed away on hit (spells/heavy)
    radius: float                # collision radius in tiles
    deployment_rule: str         # "friendly_zone" | "anywhere"
    spawn_offsets: Tuple[Tuple[float, float], ...]
    color_accent: Tuple[int, int, int]
    role_tag: str
    description: str


CARD_DEFINITIONS: Dict[str, CardDef] = {
    "knight": CardDef(
        card_id="knight",
        index=0,
        name="Knight",
        elixir_cost=3,
        card_type="troop",
        spawn_count=1,
        hp=660.0,
        damage=75.0,
        attack_interval=1.1,
        attack_range=1.25,
        move_speed=1.6,
        sight_range=5.5,
        target_priority="ground",
        splash_radius=0.0,
        projectile_speed=0.0,
        tower_damage_mult=1.0,
        knockback=0.0,
        radius=0.55,
        deployment_rule="friendly_zone",
        spawn_offsets=((0.0, 0.0),),
        color_accent=(210, 175, 85),
        role_tag="Mini-Tank",
        description="Balanced armored swordsman with reliable health and steady strikes.",
    ),
    "archers": CardDef(
        card_id="archers",
        index=1,
        name="Archers",
        elixir_cost=3,
        card_type="troop",
        spawn_count=2,
        hp=150.0,
        damage=46.0,
        attack_interval=0.9,
        attack_range=5.5,
        move_speed=1.7,
        sight_range=6.5,
        target_priority="all",
        splash_radius=0.0,
        projectile_speed=14.0,
        tower_damage_mult=1.0,
        knockback=0.0,
        radius=0.40,
        deployment_rule="friendly_zone",
        spawn_offsets=((-0.65, 0.0), (0.65, 0.0)),
        color_accent=(235, 115, 165),
        role_tag="Ranged Duo",
        description="Pair of sharpshooters firing arrows from behind frontline tanks.",
    ),
    "giant": CardDef(
        card_id="giant",
        index=2,
        name="Giant",
        elixir_cost=5,
        card_type="troop",
        spawn_count=1,
        hp=1850.0,
        damage=115.0,
        attack_interval=1.5,
        attack_range=1.35,
        move_speed=1.05,
        sight_range=8.0,
        target_priority="buildings",
        splash_radius=0.0,
        projectile_speed=0.0,
        tower_damage_mult=1.0,
        knockback=0.0,
        radius=0.80,
        deployment_rule="friendly_zone",
        spawn_offsets=((0.0, 0.0),),
        color_accent=(215, 140, 80),
        role_tag="Siege Tank",
        description="Slow colossus that ignores enemy troops and marches straight for towers.",
    ),
    "skeleton_squad": CardDef(
        card_id="skeleton_squad",
        index=3,
        name="Skeleton Squad",
        elixir_cost=3,
        card_type="troop",
        spawn_count=6,
        hp=45.0,
        damage=35.0,
        attack_interval=1.0,
        attack_range=1.0,
        move_speed=2.3,
        sight_range=5.5,
        target_priority="ground",
        splash_radius=0.0,
        projectile_speed=0.0,
        tower_damage_mult=1.0,
        knockback=0.0,
        radius=0.30,
        deployment_rule="friendly_zone",
        spawn_offsets=(
            (-0.7, -0.45),
            (0.0, -0.7),
            (0.7, -0.45),
            (-0.7, 0.45),
            (0.0, 0.7),
            (0.7, 0.45),
        ),
        color_accent=(225, 230, 235),
        role_tag="Swarm",
        description="Six rapid melee skeletons that overwhelm single-target tanks.",
    ),
    "fireball": CardDef(
        card_id="fireball",
        index=4,
        name="Fireball",
        elixir_cost=4,
        card_type="spell",
        spawn_count=0,
        hp=0.0,
        damage=325.0,
        attack_interval=0.0,
        attack_range=0.0,
        move_speed=0.0,
        sight_range=0.0,
        target_priority="spell_area",
        splash_radius=2.5,
        projectile_speed=18.0,
        tower_damage_mult=0.35,
        knockback=1.4,
        radius=2.5,
        deployment_rule="anywhere",
        spawn_offsets=((0.0, 0.0),),
        color_accent=(255, 115, 45),
        role_tag="Area Spell",
        description="Launches a blazing meteor anywhere on the arena, dealing splash & knockback.",
    ),
    "iron_sentinel": CardDef(
        card_id="iron_sentinel",
        index=5,
        name="Iron Sentinel",
        elixir_cost=4,
        card_type="troop",
        spawn_count=1,
        hp=650.0,
        damage=310.0,
        attack_interval=1.6,
        attack_range=1.25,
        move_speed=2.1,
        sight_range=5.5,
        target_priority="ground",
        splash_radius=0.0,
        projectile_speed=0.0,
        tower_damage_mult=1.0,
        knockback=0.0,
        radius=0.55,
        deployment_rule="friendly_zone",
        spawn_offsets=((0.0, 0.0),),
        color_accent=(95, 220, 255),
        role_tag="Heavy Striker",
        description="Armored construct wielding an energy blade for devastating single-target hits.",
    ),
    "spear_raiders": CardDef(
        card_id="spear_raiders",
        index=6,
        name="Spear Raiders",
        elixir_cost=2,
        card_type="troop",
        spawn_count=3,
        hp=70.0,
        damage=33.0,
        attack_interval=1.2,
        attack_range=5.0,
        move_speed=2.4,
        sight_range=6.0,
        target_priority="all",
        splash_radius=0.0,
        projectile_speed=13.0,
        tower_damage_mult=1.0,
        knockback=0.0,
        radius=0.34,
        deployment_rule="friendly_zone",
        spawn_offsets=((-0.65, 0.35), (0.65, 0.35), (0.0, -0.45)),
        color_accent=(115, 225, 115),
        role_tag="Cycle Ranged",
        description="Cheap trio of nimble javelin throwers ideal for pressure and cycling.",
    ),
    "cyclone_warden": CardDef(
        card_id="cyclone_warden",
        index=7,
        name="Cyclone Warden",
        elixir_cost=4,
        card_type="troop",
        spawn_count=1,
        hp=880.0,
        damage=115.0,
        attack_interval=1.4,
        attack_range=1.35,
        move_speed=1.6,
        sight_range=5.5,
        target_priority="ground",
        splash_radius=1.65,
        projectile_speed=0.0,
        tower_damage_mult=1.0,
        knockback=0.25,
        radius=0.60,
        deployment_rule="friendly_zone",
        spawn_offsets=((0.0, 0.0),),
        color_accent=(240, 95, 75),
        role_tag="Area Brawler",
        description="Whirling axe champion whose 360-degree cleave clears entire enemy squads.",
    ),
}

CARD_IDS: List[str] = list(CARD_DEFINITIONS.keys())
DEFAULT_DECK: List[str] = list(CARD_IDS)
CARD_INDEX_TO_ID: Dict[int, str] = {c.index: cid for cid, c in CARD_DEFINITIONS.items()}
