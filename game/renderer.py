"""Polished 2D Pygame renderer for ROYALE-MIND Arena, Menu, HUD, and Telemetry."""

import math
from typing import Dict, List, Optional, Tuple

import pygame

from config.game_config import (
    ARENA_HEIGHT,
    ARENA_WIDTH,
    BRIDGE_LEFT_X,
    BRIDGE_RIGHT_X,
    BRIDGE_WIDTH,
    CARD_DEFINITIONS,
    MAX_ELIXIR,
    RIVER_Y_MAX,
    RIVER_Y_MIN,
)
from game.arena import get_unlocked_pockets, is_legal_deployment_world
from game.controls import ArenaViewport, HumanController, LocalPlayer2KeyboardController
from game.engine import GameEngine
from game.towers import Tower
from game.troops import Troop


# Dark gaming palette
BG_DARK = (14, 17, 25)
PANEL_BG = (22, 27, 39)
PANEL_BORDER = (46, 56, 78)
TEXT_PRIMARY = (238, 242, 250)
TEXT_MUTED = (148, 160, 184)
ACCENT_GOLD = (246, 196, 69)
ACCENT_BLUE = (64, 165, 255)
ACCENT_RED = (242, 85, 96)
ACCENT_PURPLE = (192, 92, 255)
ACCENT_GREEN = (62, 214, 134)
ACCENT_AMBER = (255, 170, 51)


class ArenaRenderer:
    """Renders the ROYALE-MIND battlefield, card deck tray, AI telemetry panel, and match overlays."""

    def __init__(self, width: int = 1220, height: int = 860, title: str = "ROYALE-MIND Arena"):
        if not pygame.get_init():
            pygame.init()
        pygame.font.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()

        # Fonts
        self.font_title = pygame.font.SysFont("segoeui", 28, bold=True)
        self.font_h2 = pygame.font.SysFont("segoeui", 20, bold=True)
        self.font_body = pygame.font.SysFont("segoeui", 15)
        self.font_small = pygame.font.SysFont("segoeui", 13)
        self.font_tiny = pygame.font.SysFont("segoeui", 11, bold=True)
        self.font_mono = pygame.font.SysFont("consolas", 14)

        # Arena layout: left/center battlefield + bottom card tray; right side telemetry panel
        arena_h = 684
        arena_w = int(arena_h * (ARENA_WIDTH / ARENA_HEIGHT))  # ~385 -> let's use 414 x 736? Wait:
        # 18:32 = 9:16 -> 396 x 704 leaves 156 px at bottom for tray!
        arena_w = 396
        arena_h = 704
        self.viewport = ArenaViewport(x=24, y=18, width=arena_w, height=arena_h)
        self.tray_rect = pygame.Rect(24, self.viewport.y + arena_h + 10, arena_w + 300, 118)
        self.panel_rect = pygame.Rect(self.viewport.x + arena_w + 22, 18, width - (self.viewport.x + arena_w + 46), 704)

        self._grass_surface = self._build_arena_background()
        self._anim_time = 0.0

    def _build_arena_background(self) -> pygame.Surface:
        """Pre-render crisp checkerboard grass turf, lanes, river, and bridges."""
        w, h = self.viewport.width, self.viewport.height
        surf = pygame.Surface((w, h))
        tile_w = w / ARENA_WIDTH
        tile_h = h / ARENA_HEIGHT

        for gy in range(int(ARENA_HEIGHT)):
            for gx in range(int(ARENA_WIDTH)):
                rx = int(gx * tile_w)
                ry = int(gy * tile_h)
                rw = int((gx + 1) * tile_w) - rx + 1
                rh = int((gy + 1) * tile_h) - ry + 1

                # Territory shading (top vs bottom)
                if gy < int(RIVER_Y_MIN):
                    c1, c2 = (44, 96, 56), (50, 106, 62)
                else:
                    c1, c2 = (52, 118, 66), (58, 128, 72)

                color = c1 if (gx + gy) % 2 == 0 else c2
                # Subtle lane highlight
                if abs((gx + 0.5) - 3.5) <= 1.0 or abs((gx + 0.5) - 14.5) <= 1.0:
                    color = (color[0] + 10, color[1] + 10, color[2] + 6)
                pygame.draw.rect(surf, color, (rx, ry, rw, rh))

        # River band
        ry_min = int((RIVER_Y_MIN / ARENA_HEIGHT) * h)
        ry_max = int((RIVER_Y_MAX / ARENA_HEIGHT) * h)
        pygame.draw.rect(surf, (28, 108, 168), (0, ry_min, w, ry_max - ry_min))
        pygame.draw.line(surf, (88, 175, 232), (0, ry_min + 2), (w, ry_min + 2), 2)
        pygame.draw.line(surf, (20, 76, 126), (0, ry_max - 2), (w, ry_max - 2), 2)

        # Bridges
        for bx in (BRIDGE_LEFT_X, BRIDGE_RIGHT_X):
            x0 = int(((bx - BRIDGE_WIDTH * 0.5) / ARENA_WIDTH) * w)
            bw = int((BRIDGE_WIDTH / ARENA_WIDTH) * w)
            bridge_rect = pygame.Rect(x0, ry_min - 3, bw, (ry_max - ry_min) + 6)
            pygame.draw.rect(surf, (132, 92, 54), bridge_rect, border_radius=4)
            pygame.draw.rect(surf, (82, 54, 30), bridge_rect, 2, border_radius=4)
            for plank_y in range(ry_min + 2, ry_max, 8):
                pygame.draw.line(surf, (96, 64, 36), (x0 + 3, plank_y), (x0 + bw - 3, plank_y), 2)

        # Outer stone border
        pygame.draw.rect(surf, (68, 78, 96), (0, 0, w, h), 3)
        return surf

    def _draw_card_emblem(self, surf: pygame.Surface, card_id: str, cx: int, cy: int, size: int, team_color: Tuple[int, int, int]) -> None:
        """Original geometric vector icons for all 8 card types."""
        accent = CARD_DEFINITIONS[card_id].color_accent
        r = max(6, size)
        if card_id == "knight":
            pygame.draw.circle(surf, team_color, (cx, cy), r)
            pygame.draw.circle(surf, accent, (cx, cy), r - 3, 2)
            pygame.draw.line(surf, (235, 240, 248), (cx - r // 2, cy + r // 2), (cx + r // 2, cy - r // 2), 3)
        elif card_id == "archers":
            pygame.draw.circle(surf, accent, (cx - r // 3, cy), max(4, r // 2))
            pygame.draw.circle(surf, team_color, (cx + r // 3, cy), max(4, r // 2))
            pygame.draw.arc(surf, (245, 220, 140), (cx - r // 2, cy - r // 2, r, r), -1.1, 1.1, 2)
        elif card_id == "giant":
            pygame.draw.rect(surf, accent, (cx - r, cy - r + 2, r * 2, r * 2 - 4), border_radius=6)
            pygame.draw.rect(surf, team_color, (cx - r + 2, cy - r + 4, r * 2 - 4, r), border_radius=4)
        elif card_id == "skeleton_squad":
            for ox, oy in ((-r // 2, -r // 3), (r // 2, -r // 3), (0, r // 2)):
                pygame.draw.circle(surf, (236, 240, 245), (cx + ox, cy + oy), max(3, r // 3))
                pygame.draw.circle(surf, (30, 34, 42), (cx + ox - 1, cy + oy), 1)
        elif card_id == "fireball":
            pygame.draw.circle(surf, (255, 92, 32), (cx, cy), r)
            pygame.draw.circle(surf, (255, 200, 68), (cx - 2, cy - 2), max(3, r // 2))
        elif card_id == "iron_sentinel":
            pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
            pygame.draw.polygon(surf, (45, 55, 72), pts)
            pygame.draw.polygon(surf, accent, pts, 2)
            pygame.draw.rect(surf, accent, (cx - r // 2, cy - 2, r, 4))
        elif card_id == "spear_raiders":
            pts = [(cx, cy - r), (cx + r - 2, cy + r - 2), (cx - r + 2, cy + r - 2)]
            pygame.draw.polygon(surf, accent, pts)
            pygame.draw.line(surf, (230, 200, 120), (cx - r, cy + r // 2), (cx + r, cy - r // 2), 2)
        elif card_id == "cyclone_warden":
            pygame.draw.circle(surf, team_color, (cx, cy), r - 1)
            pygame.draw.circle(surf, accent, (cx, cy), r + 2, 2)
            pygame.draw.line(surf, (240, 240, 245), (cx - r, cy), (cx + r, cy), 3)

    def _draw_deployment_overlay(
        self,
        engine: GameEngine,
        controller: Optional[HumanController],
    ) -> None:
        if controller is None or controller.selected_slot is None:
            return
        p = engine.state.players[0]
        if controller.selected_slot >= len(p.deck.hand):
            return
        card_id = p.deck.hand[controller.selected_slot]
        card = CARD_DEFINITIONS[card_id]

        # Highlight unlocked pocket zones or friendly territory subtly while placing troops
        overlay = pygame.Surface((self.viewport.width, self.viewport.height), pygame.SRCALPHA)
        if card.card_type == "troop":
            y_div = int((RIVER_Y_MAX / ARENA_HEIGHT) * self.viewport.height)
            pygame.draw.rect(
                overlay,
                (64, 210, 140, 26),
                (0, y_div, self.viewport.width, self.viewport.height - y_div),
            )
            left_p, right_p = get_unlocked_pockets(engine.state.players[1].towers)
            p_y0 = int((10.5 / ARENA_HEIGHT) * self.viewport.height)
            p_y1 = int((RIVER_Y_MIN / ARENA_HEIGHT) * self.viewport.height)
            if left_p:
                pygame.draw.rect(overlay, (64, 210, 140, 32), (0, p_y0, self.viewport.width // 2, p_y1 - p_y0))
            if right_p:
                pygame.draw.rect(
                    overlay,
                    (64, 210, 140, 32),
                    (self.viewport.width // 2, p_y0, self.viewport.width // 2, p_y1 - p_y0),
                )

        if controller.hover_world is not None:
            wx, wy = controller.hover_world
            sx, sy = self.viewport.world_to_screen(wx, wy)
            local_x, local_y = sx - self.viewport.x, sy - self.viewport.y
            legal = is_legal_deployment_world(
                0,
                card.card_type,
                card.deployment_rule,
                wx,
                wy,
                engine.get_all_towers(),
                engine.state.players[1].towers,
            )
            affordable = p.elixir + 1e-6 >= card.elixir_cost
            color = (70, 235, 145, 95) if (legal and affordable) else (245, 75, 85, 95)
            border = (110, 255, 180) if (legal and affordable) else (255, 100, 100)
            rad_px = int((card.splash_radius if card.splash_radius > 0 else 0.9) * (self.viewport.width / ARENA_WIDTH))
            pygame.draw.circle(overlay, color, (local_x, local_y), rad_px)
            pygame.draw.circle(overlay, border, (local_x, local_y), rad_px, 2)

        self.screen.blit(overlay, (self.viewport.x, self.viewport.y))

    def _draw_tower(self, tower: Tower) -> None:
        sx, sy = self.viewport.world_to_screen(tower.x, tower.y)
        r_px = int(tower.radius * (self.viewport.width / ARENA_WIDTH))
        if not tower.alive:
            pygame.draw.circle(self.screen, (48, 52, 60), (sx, sy), max(10, r_px - 4))
            pygame.draw.circle(self.screen, (85, 90, 102), (sx, sy), max(10, r_px - 4), 2)
            return

        team_col = ACCENT_BLUE if tower.player_id == 0 else ACCENT_RED
        base_col = (56, 68, 92) if tower.player_id == 0 else (92, 54, 62)

        rect = pygame.Rect(sx - r_px, sy - r_px, r_px * 2, r_px * 2)
        pygame.draw.rect(self.screen, (20, 24, 34), rect.inflate(4, 4), border_radius=8)
        pygame.draw.rect(self.screen, base_col, rect, border_radius=7)
        pygame.draw.rect(self.screen, team_col, rect, 3, border_radius=7)

        # Crown / turret detail
        if tower.role == "king":
            crown_col = ACCENT_GOLD if tower.active else (140, 145, 160)
            pygame.draw.circle(self.screen, crown_col, (sx, sy), max(6, r_px // 2))
            if not tower.active:
                z_txt = self.font_tiny.render("SLEEP", True, TEXT_PRIMARY)
                self.screen.blit(z_txt, (sx - z_txt.get_width() // 2, sy - 6))
        else:
            pygame.draw.circle(self.screen, team_col, (sx, sy), max(5, r_px // 3))

        # Health bar above/below tower
        bw = r_px * 2 + 10
        bh = 7
        bx = sx - bw // 2
        by = sy - r_px - 14 if tower.player_id == 1 else sy + r_px + 6
        pygame.draw.rect(self.screen, (15, 18, 25), (bx - 1, by - 1, bw + 2, bh + 2), border_radius=3)
        fill_w = max(0, int(bw * tower.hp_ratio))
        pygame.draw.rect(self.screen, team_col, (bx, by, fill_w, bh), border_radius=2)
        hp_txt = self.font_tiny.render(f"{int(math.ceil(tower.hp))}", True, TEXT_PRIMARY)
        self.screen.blit(hp_txt, (sx - hp_txt.get_width() // 2, by - 13 if tower.player_id == 1 else by + 8))

    def _draw_troop(self, troop: Troop) -> None:
        sx, sy = self.viewport.world_to_screen(troop.x, troop.y)
        r_px = max(7, int(troop.radius * (self.viewport.width / ARENA_WIDTH)))
        team_col = ACCENT_BLUE if troop.player_id == 0 else ACCENT_RED

        # Shadow
        pygame.draw.ellipse(self.screen, (18, 24, 22), (sx - r_px, sy + r_px // 2, r_px * 2, max(4, r_px // 2)))

        # Pulse on attack
        pulse = int(troop.attack_anim * 3)
        pygame.draw.circle(self.screen, (20, 24, 32), (sx, sy), r_px + 2 + pulse)
        self._draw_card_emblem(self.screen, troop.card_id, sx, sy, r_px, team_col)

        # Mini health bar if damaged or tanky
        if troop.hp < troop.max_hp or troop.max_hp >= 500:
            bw = max(18, r_px * 2 + 4)
            bh = 4
            bx = sx - bw // 2
            by = sy - r_px - 8
            pygame.draw.rect(self.screen, (14, 16, 22), (bx - 1, by - 1, bw + 2, bh + 2))
            pygame.draw.rect(self.screen, team_col, (bx, by, int(bw * troop.hp_ratio), bh))

    def _draw_projectiles_and_effects(self, engine: GameEngine) -> None:
        for pr in engine.state.projectiles:
            sx, sy = self.viewport.world_to_screen(pr.x, pr.y)
            if pr.kind == "fireball":
                arc_lift = int(math.sin(pr.progress * math.pi) * 28)
                pygame.draw.circle(self.screen, (255, 95, 30), (sx, sy - arc_lift), 13)
                pygame.draw.circle(self.screen, (255, 220, 95), (sx, sy - arc_lift), 7)
                tx, ty = self.viewport.world_to_screen(pr.target_x, pr.target_y)
                pygame.draw.circle(self.screen, (255, 110, 45), (tx, ty), 10, 1)
            else:
                pygame.draw.circle(self.screen, pr.color, (sx, sy), 4)
                pygame.draw.circle(self.screen, (255, 255, 255), (sx, sy), 2)

        for ef in engine.state.effects:
            sx, sy = self.viewport.world_to_screen(ef.x, ef.y)
            ratio = max(0.0, ef.ttl / ef.max_ttl) if ef.max_ttl > 0 else 0.0
            rad = max(4, int(ef.radius * (self.viewport.width / ARENA_WIDTH) * (1.15 - 0.35 * ratio)))
            surf = pygame.Surface((rad * 2 + 4, rad * 2 + 4), pygame.SRCALPHA)
            alpha = int(190 * ratio)
            pygame.draw.circle(surf, (*ef.color, alpha), (rad + 2, rad + 2), rad, 3)
            self.screen.blit(surf, (sx - rad - 2, sy - rad - 2))

    def _draw_card_tray(self, engine: GameEngine, controller: Optional[HumanController]) -> None:
        p0 = engine.state.players[0]
        pygame.draw.rect(self.screen, PANEL_BG, self.tray_rect, border_radius=12)
        pygame.draw.rect(self.screen, PANEL_BORDER, self.tray_rect, 2, border_radius=12)

        # Elixir bar along top of tray
        bar_x = self.tray_rect.x + 14
        bar_y = self.tray_rect.y + 10
        bar_w = self.tray_rect.width - 28
        bar_h = 18
        pygame.draw.rect(self.screen, (14, 16, 24), (bar_x, bar_y, bar_w, bar_h), border_radius=6)
        fill_w = int((p0.elixir / MAX_ELIXIR) * bar_w)
        elixir_col = (212, 85, 255) if engine.state.double_elixir else ACCENT_PURPLE
        if fill_w > 0:
            pygame.draw.rect(self.screen, elixir_col, (bar_x, bar_y, fill_w, bar_h), border_radius=6)
        for seg in range(1, 10):
            sx = bar_x + int((seg / 10.0) * bar_w)
            pygame.draw.line(self.screen, (32, 36, 52), (sx, bar_y + 2), (sx, bar_y + bar_h - 2), 1)

        elx_lbl = self.font_tiny.render(
            f"ELIXIR {p0.elixir:.1f} / 10" + ("   [2x ELIXIR]" if engine.state.double_elixir else ""),
            True,
            TEXT_PRIMARY,
        )
        self.screen.blit(elx_lbl, (bar_x + 10, bar_y + 2))

        # 4 Hand Cards + Next Card preview
        card_y = bar_y + 26
        card_w = 124
        card_h = 74
        gap = 10
        rects: List[pygame.Rect] = []
        for slot in range(4):
            cx = bar_x + slot * (card_w + gap)
            rect = pygame.Rect(cx, card_y, card_w, card_h)
            rects.append(rect)
            cid = p0.deck.hand[slot]
            cdef = CARD_DEFINITIONS[cid]
            affordable = p0.elixir + 1e-6 >= cdef.elixir_cost
            selected = controller is not None and controller.selected_slot == slot

            bg = (36, 46, 68) if affordable else (22, 25, 34)
            border = ACCENT_GOLD if selected else ((88, 128, 185) if affordable else (48, 52, 65))
            pygame.draw.rect(self.screen, bg, rect, border_radius=9)
            pygame.draw.rect(self.screen, border, rect, 3 if selected else 1, border_radius=9)

            self._draw_card_emblem(self.screen, cid, cx + 26, card_y + 34, 15, ACCENT_BLUE)
            name_surf = self.font_tiny.render(cdef.name, True, TEXT_PRIMARY if affordable else TEXT_MUTED)
            role_surf = self.font_tiny.render(cdef.role_tag, True, TEXT_MUTED)
            self.screen.blit(name_surf, (cx + 48, card_y + 12))
            self.screen.blit(role_surf, (cx + 48, card_y + 28))

            # Cost badge & hotkey
            pygame.draw.circle(self.screen, ACCENT_PURPLE if affordable else (75, 55, 95), (cx + 15, card_y + 15), 11)
            cost_s = self.font_tiny.render(str(cdef.elixir_cost), True, TEXT_PRIMARY)
            self.screen.blit(cost_s, (cx + 15 - cost_s.get_width() // 2, card_y + 8))
            key_s = self.font_tiny.render(f"[{slot + 1}]", True, ACCENT_GOLD if selected else TEXT_MUTED)
            self.screen.blit(key_s, (cx + card_w - 24, card_y + card_h - 18))

        if controller is not None:
            controller.set_card_rects(rects)

        # Next card preview
        nx = bar_x + 4 * (card_w + gap) + 12
        next_rect = pygame.Rect(nx, card_y + 6, 126, 62)
        pygame.draw.rect(self.screen, (18, 22, 32), next_rect, border_radius=8)
        pygame.draw.rect(self.screen, PANEL_BORDER, next_rect, 1, border_radius=8)
        ncid = p0.deck.next_card
        ncdef = CARD_DEFINITIONS[ncid]
        self.screen.blit(self.font_tiny.render("NEXT CARD", True, TEXT_MUTED), (nx + 10, card_y + 10))
        self.screen.blit(self.font_tiny.render(f"{ncdef.name} ({ncdef.elixir_cost})", True, TEXT_PRIMARY), (nx + 10, card_y + 28))
        self._draw_card_emblem(self.screen, ncid, nx + 104, card_y + 42, 11, ACCENT_BLUE)

    def _draw_telemetry_panel(
        self,
        engine: GameEngine,
        opponent_label: str,
        is_neural: bool,
        is_trained: bool,
        ai_status: Optional[dict],
        fps: float,
        player1_label: str = "Human (Player 1)",
    ) -> None:
        pygame.draw.rect(self.screen, PANEL_BG, self.panel_rect, border_radius=12)
        pygame.draw.rect(self.screen, PANEL_BORDER, self.panel_rect, 2, border_radius=12)

        x = self.panel_rect.x + 20
        y = self.panel_rect.y + 18
        w = self.panel_rect.width - 40

        # Header
        self.screen.blit(self.font_title.render("ROYALE-MIND", True, ACCENT_GOLD), (x, y))
        fps_surf = self.font_mono.render(f"{fps:4.1f} FPS", True, ACCENT_GREEN)
        self.screen.blit(fps_surf, (x + w - fps_surf.get_width(), y + 8))
        y += 40

        # Match clock & score box
        clock_box = pygame.Rect(x, y, w, 82)
        pygame.draw.rect(self.screen, (16, 20, 30), clock_box, border_radius=10)
        pygame.draw.rect(self.screen, PANEL_BORDER, clock_box, 1, border_radius=10)

        mins = int(engine.state.remaining_time // 60)
        secs = int(engine.state.remaining_time % 60)
        phase = "OVERTIME" if engine.state.in_overtime else ("2x ELIXIR" if engine.state.double_elixir else "REGULATION")
        phase_col = ACCENT_AMBER if engine.state.in_overtime else (ACCENT_PURPLE if engine.state.double_elixir else TEXT_MUTED)

        p0 = engine.state.players[0]
        p1 = engine.state.players[1]
        self.screen.blit(self.font_title.render(f"{mins:02d}:{secs:02d}", True, TEXT_PRIMARY), (x + 16, y + 12))
        self.screen.blit(self.font_tiny.render(phase, True, phase_col), (x + 18, y + 50))

        score_surf = self.font_title.render(f"{p0.crowns}  :  {p1.crowns}", True, TEXT_PRIMARY)
        self.screen.blit(score_surf, (x + w - score_surf.get_width() - 22, y + 12))
        lbl_s = self.font_tiny.render("BLUE CROWNS  vs  RED CROWNS", True, TEXT_MUTED)
        self.screen.blit(lbl_s, (x + w - lbl_s.get_width() - 16, y + 52))
        y += 96

        # Opponent status badge (transparently honest!)
        if is_neural and not is_trained:
            badge_bg, badge_border, badge_col = (64, 34, 24), ACCENT_AMBER, ACCENT_AMBER
        elif is_neural and is_trained:
            badge_bg, badge_border, badge_col = (20, 58, 44), ACCENT_GREEN, ACCENT_GREEN
        else:
            badge_bg, badge_border, badge_col = (34, 42, 60), ACCENT_BLUE, ACCENT_BLUE

        opp_box = pygame.Rect(x, y, w, 72)
        pygame.draw.rect(self.screen, badge_bg, opp_box, border_radius=10)
        pygame.draw.rect(self.screen, badge_border, opp_box, 2, border_radius=10)
        self.screen.blit(self.font_tiny.render(f"PLAYER (BOTTOM): {player1_label}", True, TEXT_MUTED), (x + 14, y + 8))
        self.screen.blit(self.font_tiny.render("OPPONENT (TOP):", True, TEXT_MUTED), (x + 14, y + 28))
        self.screen.blit(self.font_body.render(opponent_label, True, badge_col), (x + 14, y + 44))
        y += 86

        # Tower HP comparison bars
        self.screen.blit(self.font_h2.render("Tower Integrity", True, TEXT_PRIMARY), (x, y))
        y += 28
        for role_key, label in (("left_princess", "Left Tower"), ("right_princess", "Right Tower"), ("king", "King Tower")):
            tw0 = p0.towers[role_key]
            tw1 = p1.towers[role_key]
            self.screen.blit(self.font_small.render(label, True, TEXT_MUTED), (x, y))
            self.screen.blit(
                self.font_mono.render(f"Blue {int(tw0.hp):4d} | Red {int(tw1.hp):4d}", True, TEXT_PRIMARY),
                (x + w - 180, y),
            )
            y += 20
            half_w = (w - 10) // 2
            pygame.draw.rect(self.screen, (14, 16, 24), (x, y, half_w, 7), border_radius=3)
            pygame.draw.rect(self.screen, ACCENT_BLUE, (x, y, int(half_w * tw0.hp_ratio), 7), border_radius=3)
            pygame.draw.rect(self.screen, (14, 16, 24), (x + half_w + 10, y, half_w, 7), border_radius=3)
            pygame.draw.rect(self.screen, ACCENT_RED, (x + half_w + 10, y, int(half_w * tw1.hp_ratio), 7), border_radius=3)
            y += 16
        y += 10

        # Real-time AI Telemetry & Action Log
        ai_box = pygame.Rect(x, y, w, self.panel_rect.bottom - y - 16)
        pygame.draw.rect(self.screen, (16, 20, 30), ai_box, border_radius=10)
        pygame.draw.rect(self.screen, PANEL_BORDER, ai_box, 1, border_radius=10)
        ay = y + 12
        self.screen.blit(self.font_h2.render("AI Decision Telemetry", True, TEXT_PRIMARY), (x + 14, ay))
        ay += 28

        if ai_status is not None:
            lines = [
                f"Device: {ai_status.get('device', 'cpu')}   |   Latency: {ai_status.get('last_latency_ms', 0.0):.2f} ms",
                f"Critic V(s): {ai_status.get('last_value', 0.0):+.3f}   |   Inferences: {ai_status.get('inferences', 0)}",
                f"Latest Action: {ai_status.get('last_decision', 'WAIT')}",
                f"Opp Elixir: {p1.elixir:4.1f}/10   |   Dmg Dealt: {int(p0.tower_damage_dealt)} vs {int(p1.tower_damage_dealt)}",
            ]
            for line in lines:
                self.screen.blit(self.font_mono.render(line, True, TEXT_PRIMARY), (x + 14, ay))
                ay += 20
            ay += 8
            self.screen.blit(self.font_tiny.render("RECENT DECISIONS:", True, TEXT_MUTED), (x + 14, ay))
            ay += 18
            hist = ai_status.get("action_history", [])[-7:]
            for item in reversed(hist):
                if ay > ai_box.bottom - 20:
                    break
                msg = f"[{item['time']:5.1f}s] {item['decision']} (V={item['value']:+.2f})"
                self.screen.blit(self.font_mono.render(msg[:58], True, TEXT_MUTED), (x + 14, ay))
                ay += 18
        else:
            lines = [
                f"Opponent Elixir: {p1.elixir:4.1f} / 10.0",
                f"Blue Cards Played: {p0.cards_played}   |   Red Cards Played: {p1.cards_played}",
                f"Blue Tower Dmg: {int(p0.tower_damage_dealt)}   |   Red Tower Dmg: {int(p1.tower_damage_dealt)}",
                "Controls: Click card or press [1-4], click arena to deploy.",
                "Press [ESC] to deselect or return to menu after match.",
            ]
            for line in lines:
                self.screen.blit(self.font_body.render(line, True, TEXT_MUTED), (x + 14, ay))
                ay += 24

    def _draw_match_result_overlay(self, engine: GameEngine) -> Tuple[pygame.Rect, pygame.Rect]:
        overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        overlay.fill((8, 10, 16, 185))
        self.screen.blit(overlay, (0, 0))

        box = pygame.Rect(self.width // 2 - 240, self.height // 2 - 170, 480, 340)
        pygame.draw.rect(self.screen, PANEL_BG, box, border_radius=16)
        pygame.draw.rect(self.screen, ACCENT_GOLD, box, 2, border_radius=16)

        winner = engine.state.winner
        if winner == 0:
            title, col = "VICTORY!", ACCENT_BLUE
        elif winner == 1:
            title, col = "DEFEAT", ACCENT_RED
        else:
            title, col = "DRAW", ACCENT_GOLD

        t_surf = self.font_title.render(title, True, col)
        self.screen.blit(t_surf, (box.centerx - t_surf.get_width() // 2, box.y + 26))

        p0, p1 = engine.state.players[0], engine.state.players[1]
        summary = [
            f"Final Crowns:  Blue {p0.crowns}  -  {p1.crowns} Red",
            f"Reason: {engine.state.end_reason}  |  Duration: {engine.state.elapsed_time:.1f}s",
            f"Tower Damage Dealt: Blue {int(p0.tower_damage_dealt)} vs Red {int(p1.tower_damage_dealt)}",
            f"Elixir Spent: Blue {p0.elixir_spent:.1f} vs Red {p1.elixir_spent:.1f}",
            f"Elixir Wasted: Blue {p0.elixir_wasted:.1f} vs Red {p1.elixir_wasted:.1f}",
        ]
        sy = box.y + 82
        for line in summary:
            s = self.font_body.render(line, True, TEXT_PRIMARY)
            self.screen.blit(s, (box.centerx - s.get_width() // 2, sy))
            sy += 28

        rematch_btn = pygame.Rect(box.x + 48, box.bottom - 74, 175, 46)
        menu_btn = pygame.Rect(box.right - 223, box.bottom - 74, 175, 46)
        pygame.draw.rect(self.screen, ACCENT_BLUE, rematch_btn, border_radius=10)
        pygame.draw.rect(self.screen, (60, 72, 98), menu_btn, border_radius=10)
        r_txt = self.font_h2.render("Rematch", True, TEXT_PRIMARY)
        m_txt = self.font_h2.render("Main Menu", True, TEXT_PRIMARY)
        self.screen.blit(r_txt, (rematch_btn.centerx - r_txt.get_width() // 2, rematch_btn.centery - r_txt.get_height() // 2))
        self.screen.blit(m_txt, (menu_btn.centerx - m_txt.get_width() // 2, menu_btn.centery - m_txt.get_height() // 2))
        return rematch_btn, menu_btn

    def render_match(
        self,
        engine: GameEngine,
        controller: Optional[HumanController] = None,
        p2_cursor: Optional[LocalPlayer2KeyboardController] = None,
        opponent_label: str = "Scripted Baseline",
        is_neural: bool = False,
        is_trained: bool = False,
        ai_status: Optional[dict] = None,
        fps: float = 60.0,
        player1_label: str = "Human (Player 1)",
    ) -> Optional[Tuple[pygame.Rect, pygame.Rect]]:
        """Draw full frame for active match and return (rematch_rect, menu_rect) if done."""
        self.screen.fill(BG_DARK)
        self.screen.blit(self._grass_surface, (self.viewport.x, self.viewport.y))

        self._draw_deployment_overlay(engine, controller)

        # Draw optional Player 2 keyboard cursor for local 2P
        if p2_cursor is not None:
            px, py = self.viewport.world_to_screen(p2_cursor.cursor_x, p2_cursor.cursor_y)
            pygame.draw.circle(self.screen, ACCENT_RED, (px, py), 14, 2)

        for tw in engine.get_all_towers():
            self._draw_tower(tw)
        for tr in engine.state.troops:
            if tr.alive:
                self._draw_troop(tr)
        self._draw_projectiles_and_effects(engine)

        self._draw_card_tray(engine, controller)
        self._draw_telemetry_panel(
            engine=engine,
            opponent_label=opponent_label,
            is_neural=is_neural,
            is_trained=is_trained,
            ai_status=ai_status,
            fps=fps,
            player1_label=player1_label,
        )

        buttons = None
        if engine.state.done:
            buttons = self._draw_match_result_overlay(engine)

        pygame.display.flip()
        return buttons

    def close(self) -> None:
        if pygame.get_init():
            pygame.quit()
