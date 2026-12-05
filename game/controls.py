"""Human mouse and keyboard controls for ROYALE-MIND Arena."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import pygame

from config.game_config import ARENA_HEIGHT, ARENA_WIDTH, CARD_DEFINITIONS
from game.arena import clamp_to_arena, is_legal_deployment_world
from game.engine import GameEngine
from game.state import Action


@dataclass
class ArenaViewport:
    """Maps between screen pixel coordinates and logical (18 x 32) world coordinates."""

    x: int
    y: int
    width: int
    height: int

    def screen_to_world(self, sx: int, sy: int) -> Tuple[float, float]:
        wx = ((sx - self.x) / self.width) * ARENA_WIDTH
        wy = ((sy - self.y) / self.height) * ARENA_HEIGHT
        return wx, wy

    def world_to_screen(self, wx: float, wy: float) -> Tuple[int, int]:
        sx = int(self.x + (wx / ARENA_WIDTH) * self.width)
        sy = int(self.y + (wy / ARENA_HEIGHT) * self.height)
        return sx, sy

    def contains_screen_point(self, sx: int, sy: int) -> bool:
        return self.x <= sx <= (self.x + self.width) and self.y <= sy <= (self.y + self.height)


class HumanController:
    """Mouse + keyboard [1-4] controller for Player 0."""

    def __init__(self, player_id: int = 0):
        self.player_id = player_id
        self.selected_slot: Optional[int] = 0
        self.card_rects: List[pygame.Rect] = []
        self.hover_world: Optional[Tuple[float, float]] = None

    def set_card_rects(self, rects: List[pygame.Rect]) -> None:
        self.card_rects = rects

    def handle_event(
        self,
        event: pygame.event.Event,
        engine: GameEngine,
        viewport: ArenaViewport,
    ) -> Optional[Action]:
        """Process a single Pygame event and return an Action if player deployed."""
        p = engine.state.players[self.player_id]

        if event.type == pygame.MOUSEMOTION:
            mx, my = event.pos
            if viewport.contains_screen_point(mx, my):
                self.hover_world = viewport.screen_to_world(mx, my)
            else:
                self.hover_world = None
            return None

        if event.type == pygame.KEYDOWN:
            key_map = {
                pygame.K_1: 0,
                pygame.K_2: 1,
                pygame.K_3: 2,
                pygame.K_4: 3,
            }
            if event.key in key_map:
                self.selected_slot = key_map[event.key]
                return None
            if event.key == pygame.K_ESCAPE:
                self.selected_slot = None
                return None
            if event.key == pygame.K_SPACE and self.selected_slot is not None and self.hover_world is not None:
                return self._attempt_deploy(engine, self.hover_world[0], self.hover_world[1])

        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 3:
                self.selected_slot = None
                return None
            if event.button == 1:
                mx, my = event.pos
                # Check card tray clicks
                for idx, rect in enumerate(self.card_rects):
                    if rect.collidepoint(mx, my):
                        self.selected_slot = idx
                        return None
                # Check arena deployment click
                if viewport.contains_screen_point(mx, my) and self.selected_slot is not None:
                    wx, wy = viewport.screen_to_world(mx, my)
                    return self._attempt_deploy(engine, wx, wy)

        return None

    def _attempt_deploy(self, engine: GameEngine, wx: float, wy: float) -> Optional[Action]:
        if self.selected_slot is None:
            return None
        p = engine.state.players[self.player_id]
        enemy = engine.state.players[1 - self.player_id]
        card_id = p.deck.hand[self.selected_slot]
        card = CARD_DEFINITIONS[card_id]

        if p.elixir + 1e-6 < float(card.elixir_cost):
            return None

        wx, wy = clamp_to_arena(wx, wy, margin=0.5)
        if is_legal_deployment_world(
            player_id=self.player_id,
            card_type=card.card_type,
            deployment_rule=card.deployment_rule,
            wx=wx,
            wy=wy,
            all_towers=engine.get_all_towers(),
            enemy_towers_by_role=enemy.towers,
        ):
            return Action(
                action_type=1,
                card_slot=self.selected_slot,
                x_bin=0,
                y_bin=0,
                world_x=wx,
                world_y=wy,
            )
        return None


class LocalPlayer2KeyboardController:
    """Optional Player 2 keyboard controller (Q/W/E/R + I/J/K/L + Enter) for Local 2P."""

    def __init__(self, player_id: int = 1):
        self.player_id = player_id
        self.selected_slot: int = 0
        self.cursor_x: float = 9.0
        self.cursor_y: float = 9.5

    def handle_event(self, event: pygame.event.Event, engine: GameEngine) -> Optional[Action]:
        if event.type != pygame.KEYDOWN:
            return None
        slot_keys = {pygame.K_q: 0, pygame.K_w: 1, pygame.K_e: 2, pygame.K_r: 3}
        if event.key in slot_keys:
            self.selected_slot = slot_keys[event.key]
            return None
        step = 1.5
        if event.key == pygame.K_j:
            self.cursor_x = max(1.0, self.cursor_x - step)
        elif event.key == pygame.K_l:
            self.cursor_x = min(ARENA_WIDTH - 1.0, self.cursor_x + step)
        elif event.key == pygame.K_i:
            self.cursor_y = max(1.0, self.cursor_y - step)
        elif event.key == pygame.K_k:
            self.cursor_y = min(ARENA_HEIGHT - 1.0, self.cursor_y + step)
        elif event.key == pygame.K_RETURN:
            p = engine.state.players[self.player_id]
            enemy = engine.state.players[1 - self.player_id]
            cid = p.deck.hand[self.selected_slot]
            card = CARD_DEFINITIONS[cid]
            if p.elixir + 1e-6 >= card.elixir_cost and is_legal_deployment_world(
                self.player_id,
                card.card_type,
                card.deployment_rule,
                self.cursor_x,
                self.cursor_y,
                engine.get_all_towers(),
                enemy.towers,
            ):
                return Action(
                    action_type=1,
                    card_slot=self.selected_slot,
                    world_x=self.cursor_x,
                    world_y=self.cursor_y,
                )
        return None
