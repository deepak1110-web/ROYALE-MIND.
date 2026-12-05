"""ROYALE-MIND configuration package."""

from config.game_config import (
    ARENA_HEIGHT,
    ARENA_WIDTH,
    BRIDGE_LEFT_X,
    BRIDGE_RIGHT_X,
    BRIDGE_WIDTH,
    CARD_DEFINITIONS,
    CARD_IDS,
    DEFAULT_DECK,
    DOUBLE_ELIXIR_TIME,
    ELIXIR_BASE_RATE,
    MATCH_DURATION,
    MAX_ELIXIR,
    OVERTIME_DURATION,
    RIVER_Y_MAX,
    RIVER_Y_MIN,
    START_ELIXIR,
    TICK_DT,
    CardDef,
)
from config.model_config import ModelConfig
from config.training_config import TrainingConfig

__all__ = [
    "ARENA_HEIGHT",
    "ARENA_WIDTH",
    "BRIDGE_LEFT_X",
    "BRIDGE_RIGHT_X",
    "BRIDGE_WIDTH",
    "CARD_DEFINITIONS",
    "CARD_IDS",
    "DEFAULT_DECK",
    "DOUBLE_ELIXIR_TIME",
    "ELIXIR_BASE_RATE",
    "MATCH_DURATION",
    "MAX_ELIXIR",
    "OVERTIME_DURATION",
    "RIVER_Y_MAX",
    "RIVER_Y_MIN",
    "START_ELIXIR",
    "TICK_DT",
    "CardDef",
    "ModelConfig",
    "TrainingConfig",
]
