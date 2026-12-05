"""ROYALE-MIND entry point: Interactive Pygame Arena, AI Modes, and Training CLI."""

import argparse
from pathlib import Path
import subprocess
import sys
import time
from typing import Optional

import pygame

from agent.checkpoint import find_best_trained_checkpoint, list_checkpoints
from agent.inference import RealTimeAIPlayer
from config.game_config import CARD_DEFINITIONS, TICK_DT
from config.model_config import get_device_info
from game.controls import HumanController, LocalPlayer2KeyboardController
from game.engine import GameEngine
from game.renderer import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    ACCENT_GOLD,
    ACCENT_GREEN,
    ACCENT_PURPLE,
    ACCENT_RED,
    ArenaRenderer,
    BG_DARK,
    PANEL_BG,
    PANEL_BORDER,
    TEXT_MUTED,
    TEXT_PRIMARY,
)
from game.state import Action
from training.teacher import make_teacher


class RoyaleMindApp:
    """Interactive desktop GUI managing Home, Settings, Training Status, and Live Arena."""

    def __init__(self):
        self.renderer = ArenaRenderer()
        self.screen = self.renderer.screen
        self.clock = self.renderer.clock

        self.mode = "menu"  # "menu" | "battle" | "settings"
        self.selected_opp_kind = "neural"  # "neural" | "baseline" | "ai_vs_ai" | "local_2p"
        self.selected_strategy = "balanced"
        self.selected_checkpoint: Optional[str] = None
        self.decision_interval: float = 0.45
        self.game_speed: float = 1.0
        self.deterministic_ai: bool = False

        self.hw_info = get_device_info()
        self.checkpoints = list_checkpoints("checkpoints")
        best = find_best_trained_checkpoint("checkpoints")
        if best is not None:
            self.selected_checkpoint = str(best)

        self.bg_train_proc: Optional[subprocess.Popen] = None
        self.status_banner: str = ""

    def _refresh_checkpoints(self) -> None:
        self.checkpoints = list_checkpoints("checkpoints")
        if self.selected_checkpoint and not Path(self.selected_checkpoint).exists():
            self.selected_checkpoint = None
        if self.selected_checkpoint is None:
            best = find_best_trained_checkpoint("checkpoints")
            if best is not None:
                self.selected_checkpoint = str(best)

    def _draw_button(self, rect: pygame.Rect, label: str, sub: str = "", active: bool = False, color=ACCENT_BLUE) -> None:
        bg = (34, 46, 70) if active else (24, 30, 44)
        border = color if active else PANEL_BORDER
        pygame.draw.rect(self.screen, bg, rect, border_radius=10)
        pygame.draw.rect(self.screen, border, rect, 2, border_radius=10)
        t = self.renderer.font_h2.render(label, True, TEXT_PRIMARY)
        self.screen.blit(t, (rect.x + 18, rect.y + (12 if sub else 14)))
        if sub:
            s = self.renderer.font_small.render(sub, True, TEXT_MUTED)
            self.screen.blit(s, (rect.x + 18, rect.y + 40))

    def run_menu_loop(self) -> None:
        running = True
        while running:
            self._refresh_checkpoints()
            self.screen.fill(BG_DARK)
            w, h = self.renderer.width, self.renderer.height

            # Title Banner
            title = self.renderer.font_title.render("ROYALE-MIND  —  AUTONOMOUS REAL-TIME STRATEGY AI", True, ACCENT_GOLD)
            subtitle = self.renderer.font_body.render(
                "PyTorch CNN+MLP Actor-Critic  |  Imitation Learning + PPO + Self-Play  |  20 Hz Deterministic Engine",
                True,
                TEXT_MUTED,
            )
            self.screen.blit(title, (40, 28))
            self.screen.blit(subtitle, (42, 66))

            # Hardware & Model Status card (right column)
            info_card = pygame.Rect(680, 110, 500, 340)
            pygame.draw.rect(self.screen, PANEL_BG, info_card, border_radius=12)
            pygame.draw.rect(self.screen, PANEL_BORDER, info_card, 2, border_radius=12)
            iy = info_card.y + 20
            self.screen.blit(self.renderer.font_h2.render("System & Model Status", True, TEXT_PRIMARY), (info_card.x + 20, iy))
            iy += 36

            dev_str = (
                f"CUDA ({self.hw_info['gpu_name']} - {self.hw_info['vram_total_mb']} MB)"
                if self.hw_info.get("selected_device") == "cuda"
                else "CPU Fallback"
            )
            ckpt_name = Path(self.selected_checkpoint).name if self.selected_checkpoint else "None (Untrained Random Init)"
            train_running = self.bg_train_proc is not None and self.bg_train_proc.poll() is None

            lines = [
                f"PyTorch: {self.hw_info['torch_version']}",
                f"Active Device: {dev_str}",
                f"Active Checkpoint: {ckpt_name}",
                f"Saved Checkpoints Found: {len(self.checkpoints)}",
                f"Decision Cadence: {self.decision_interval:.2f}s  |  Speed: {self.game_speed:.1f}x",
                f"Background Training: {'RUNNING...' if train_running else 'Idle'}",
            ]
            for line in lines:
                self.screen.blit(self.renderer.font_body.render(line, True, TEXT_PRIMARY), (info_card.x + 20, iy))
                iy += 28

            if self.selected_checkpoint is None:
                warn = self.renderer.font_small.render(
                    "Note: No trained checkpoint selected -> Neural AI will be labeled UNTRAINED.",
                    True,
                    ACCENT_AMBER,
                )
                self.screen.blit(warn, (info_card.x + 20, iy + 8))
            else:
                ok = self.renderer.font_small.render(
                    "Trained checkpoint ready for real-time Neural AI matches.",
                    True,
                    ACCENT_GREEN,
                )
                self.screen.blit(ok, (info_card.x + 20, iy + 8))

            # Card Roster Preview (right lower)
            deck_card = pygame.Rect(680, 470, 500, 350)
            pygame.draw.rect(self.screen, PANEL_BG, deck_card, border_radius=12)
            pygame.draw.rect(self.screen, PANEL_BORDER, deck_card, 2, border_radius=12)
            self.screen.blit(self.renderer.font_h2.render("8 Original Arena Cards", True, TEXT_PRIMARY), (deck_card.x + 20, deck_card.y + 18))
            cy = deck_card.y + 54
            for cid, cdef in CARD_DEFINITIONS.items():
                self.renderer._draw_card_emblem(self.screen, cid, deck_card.x + 34, cy + 12, 11, ACCENT_BLUE)
                line = f"{cdef.name} ({cdef.elixir_cost}) — {cdef.role_tag} | HP {int(cdef.hp)} DMG {int(cdef.damage)}"
                self.screen.blit(self.renderer.font_small.render(line, True, TEXT_PRIMARY), (deck_card.x + 56, cy + 3))
                cy += 34

            # Left column interactive buttons
            btn_neural = pygame.Rect(40, 110, 600, 74)
            btn_baseline = pygame.Rect(40, 198, 600, 74)
            btn_spectate = pygame.Rect(40, 286, 600, 74)
            btn_local2p = pygame.Rect(40, 374, 600, 74)
            btn_cycle_ckpt = pygame.Rect(40, 470, 292, 66)
            btn_cycle_strat = pygame.Rect(348, 470, 292, 66)
            btn_train_quick = pygame.Rect(40, 554, 292, 66)
            btn_speed = pygame.Rect(348, 554, 292, 66)
            btn_quit = pygame.Rect(40, 754, 600, 56)

            self._draw_button(
                btn_neural,
                "1. Battle vs Neural AI",
                f"Active model: {ckpt_name}",
                active=True,
                color=ACCENT_GREEN if self.selected_checkpoint else ACCENT_AMBER,
            )
            self._draw_button(
                btn_baseline,
                "2. Battle vs Scripted Baseline",
                f"Transparent rule-based opponent: {self.selected_strategy.title()}",
                active=False,
                color=ACCENT_BLUE,
            )
            self._draw_button(
                btn_spectate,
                "3. AI vs AI Spectate Match",
                f"Watch Neural AI ({ckpt_name}) battle Scripted ({self.selected_strategy.title()})",
                active=False,
                color=ACCENT_PURPLE,
            )
            self._draw_button(
                btn_local2p,
                "4. Local 2-Player Match",
                "P1: Mouse + [1-4]   |   P2: [Q/W/E/R] + [I/J/K/L] + [Enter]",
                active=False,
                color=ACCENT_GOLD,
            )
            self._draw_button(btn_cycle_ckpt, "Switch Checkpoint", f"Found {len(self.checkpoints)} saved .pt files")
            self._draw_button(btn_cycle_strat, "Baseline Strategy", f"Current: {self.selected_strategy.title()}")
            self._draw_button(
                btn_train_quick,
                "Start Background Training",
                "Runs Stage 2+3+4 pipeline" if not train_running else "Training in progress...",
                active=train_running,
                color=ACCENT_GREEN,
            )
            self._draw_button(btn_speed, "Battle Speed / AI Rate", f"{self.game_speed:.1f}x speed  |  {self.decision_interval:.2f}s AI")
            self._draw_button(btn_quit, "Exit ROYALE-MIND", "", color=ACCENT_RED)

            if self.status_banner:
                b_surf = self.renderer.font_small.render(self.status_banner, True, ACCENT_GOLD)
                self.screen.blit(b_surf, (42, 646))

            hint = self.renderer.font_small.render(
                "Tip: Launch full Web Training Dashboard via: python -m uvicorn backend.main:app --port 8000",
                True,
                TEXT_MUTED,
            )
            self.screen.blit(hint, (42, 690))

            pygame.display.flip()
            self.clock.tick(60)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_1:
                        self.run_battle("neural")
                    elif event.key == pygame.K_2:
                        self.run_battle("baseline")
                    elif event.key == pygame.K_3:
                        self.run_battle("ai_vs_ai")
                    elif event.key == pygame.K_4:
                        self.run_battle("local_2p")
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    pos = event.pos
                    if btn_neural.collidepoint(pos):
                        self.run_battle("neural")
                    elif btn_baseline.collidepoint(pos):
                        self.run_battle("baseline")
                    elif btn_spectate.collidepoint(pos):
                        self.run_battle("ai_vs_ai")
                    elif btn_local2p.collidepoint(pos):
                        self.run_battle("local_2p")
                    elif btn_cycle_ckpt.collidepoint(pos):
                        self._cycle_checkpoint()
                    elif btn_cycle_strat.collidepoint(pos):
                        opts = ["balanced", "defensive", "offensive", "resource"]
                        self.selected_strategy = opts[(opts.index(self.selected_strategy) + 1) % len(opts)]
                    elif btn_train_quick.collidepoint(pos):
                        self._launch_background_training()
                    elif btn_speed.collidepoint(pos):
                        speeds = [1.0, 1.5, 2.0]
                        self.game_speed = speeds[(speeds.index(self.game_speed) + 1) % len(speeds)]
                    elif btn_quit.collidepoint(pos):
                        running = False

        if self.bg_train_proc is not None and self.bg_train_proc.poll() is None:
            self.bg_train_proc.terminate()
        self.renderer.close()

    def _cycle_checkpoint(self) -> None:
        self._refresh_checkpoints()
        paths = [c["path"] for c in self.checkpoints] + [None]
        if self.selected_checkpoint in paths:
            idx = (paths.index(self.selected_checkpoint) + 1) % len(paths)
            self.selected_checkpoint = paths[idx]
        else:
            self.selected_checkpoint = paths[0]

    def _launch_background_training(self) -> None:
        if self.bg_train_proc is not None and self.bg_train_proc.poll() is None:
            self.status_banner = "Background training is already running!"
            return
        cmd = [sys.executable, str(Path(__file__).resolve()), "--mode", "train", "--stage", "full"]
        self.bg_train_proc = subprocess.Popen(cmd)
        self.status_banner = "Started background training pipeline (Stages 1-5) — checkpoints update safely!"

    def run_battle(self, mode_kind: str) -> None:
        """Execute a live real-time match loop at 60 FPS with decoupled 20 Hz simulation."""
        engine = GameEngine()
        engine.reset()

        p0_human: Optional[HumanController] = HumanController(player_id=0) if mode_kind != "ai_vs_ai" else None
        p2_human: Optional[LocalPlayer2KeyboardController] = (
            LocalPlayer2KeyboardController(player_id=1) if mode_kind == "local_2p" else None
        )

        ai_p0: Optional[RealTimeAIPlayer] = None
        ai_p1: Optional[RealTimeAIPlayer] = None
        baseline_opp = None

        if mode_kind == "neural":
            ai_p1 = RealTimeAIPlayer(
                checkpoint_path=self.selected_checkpoint,
                decision_interval=self.decision_interval,
                deterministic=self.deterministic_ai,
                auto_discover_checkpoint=(self.selected_checkpoint is None),
            )
            opp_label = ai_p1.checkpoint_label
            is_neural, is_trained = True, ai_p1.is_trained
            p1_label = "Human (Mouse + [1-4])"
        elif mode_kind == "ai_vs_ai":
            ai_p0 = RealTimeAIPlayer(
                checkpoint_path=self.selected_checkpoint,
                decision_interval=self.decision_interval,
                deterministic=self.deterministic_ai,
                auto_discover_checkpoint=(self.selected_checkpoint is None),
            )
            baseline_opp = make_teacher(self.selected_strategy, seed=777)
            opp_label = baseline_opp.label
            is_neural, is_trained = True, ai_p0.is_trained
            p1_label = ai_p0.checkpoint_label
        elif mode_kind == "local_2p":
            opp_label = "Human Player 2 (Q/W/E/R + I/J/K/L + Enter)"
            is_neural, is_trained = False, False
            p1_label = "Human Player 1 (Mouse + [1-4])"
        else:
            baseline_opp = make_teacher(self.selected_strategy, seed=42)
            opp_label = baseline_opp.label
            is_neural, is_trained = False, False
            p1_label = "Human (Mouse + [1-4])"

        accumulator = 0.0
        last_time = time.perf_counter()
        baseline_timer = 0.0
        result_buttons = None
        match_active = True

        try:
            while match_active:
                now = time.perf_counter()
                frame_dt = min(0.1, now - last_time)
                last_time = now
                accumulator += frame_dt * self.game_speed
                baseline_timer += frame_dt * self.game_speed

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE and engine.state.done:
                        match_active = False
                        break
                    if engine.state.done and event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and result_buttons:
                        rematch_btn, menu_btn = result_buttons
                        if rematch_btn.collidepoint(event.pos):
                            engine.reset()
                            accumulator = 0.0
                            baseline_timer = 0.0
                        elif menu_btn.collidepoint(event.pos):
                            match_active = False
                            break
                    elif not engine.state.done:
                        if p0_human is not None:
                            act0 = p0_human.handle_event(event, engine, self.renderer.viewport)
                            if act0 is not None:
                                engine.apply_action(0, act0)
                        if p2_human is not None:
                            act1 = p2_human.handle_event(event, engine)
                            if act1 is not None:
                                engine.apply_action(1, act1)

                if not match_active:
                    break

                # Poll asynchronous AI workers without blocking FPS
                if not engine.state.done:
                    if ai_p0 is not None:
                        act0 = ai_p0.maybe_request_and_poll(engine.get_state(0), now)
                        if act0.action_type == 1:
                            engine.apply_action(0, act0)
                    if ai_p1 is not None:
                        act1 = ai_p1.maybe_request_and_poll(engine.get_state(1), now)
                        if act1.action_type == 1:
                            engine.apply_action(1, act1)
                    elif baseline_opp is not None and baseline_timer >= self.decision_interval:
                        baseline_timer = 0.0
                        act1 = baseline_opp(engine.get_state(1), engine, 1)
                        if act1.action_type == 1:
                            engine.apply_action(1, act1)

                # Step fixed simulation physics ticks
                while accumulator >= TICK_DT and not engine.state.done:
                    engine.tick()
                    accumulator -= TICK_DT

                ai_status = None
                if ai_p1 is not None:
                    ai_status = ai_p1.get_status()
                    opp_label = ai_p1.checkpoint_label
                    is_trained = ai_p1.is_trained
                elif ai_p0 is not None:
                    ai_status = ai_p0.get_status()

                result_buttons = self.renderer.render_match(
                    engine=engine,
                    controller=p0_human,
                    p2_cursor=p2_human,
                    opponent_label=opp_label,
                    is_neural=is_neural,
                    is_trained=is_trained,
                    ai_status=ai_status,
                    fps=self.clock.get_fps(),
                    player1_label=p1_label,
                )
                self.clock.tick(60)
        finally:
            if ai_p0 is not None:
                ai_p0.close()
            if ai_p1 is not None:
                ai_p1.close()


def run_cli_training(stage: str, demo_episodes: int, ppo_updates: int, eval_episodes: int) -> None:
    from training.trainer import TrainingOrchestrator

    orch = TrainingOrchestrator()
    if stage == "stage1":
        res = orch.run_stage1_random_baseline(episodes_per_opponent=eval_episodes)
        print("Stage 1 Random Baseline Evaluation:", res)
    elif stage == "stage2":
        res = orch.run_stage2_imitation(demo_episodes=demo_episodes)
        print("Stage 2 Imitation Evaluation:", res["evaluation"])
    elif stage == "ppo":
        res = orch.run_stage3_4_ppo(total_updates=ppo_updates, use_self_play=True)
        print("Stage 3/4 PPO Self-Play Complete:", {k: v for k, v in res.items() if k != "history"})
    elif stage == "eval":
        ckpt = find_best_trained_checkpoint("checkpoints")
        if ckpt is None:
            print("No trained checkpoint found; evaluating untrained random network.")
            res = orch.run_stage1_random_baseline(episodes_per_opponent=eval_episodes)
        else:
            res = orch.run_stage5_evaluation(checkpoint_path=ckpt, episodes_per_opponent=eval_episodes)
        print("Evaluation Report:", res)
    else:
        res = orch.run_full_pipeline(
            demo_episodes=demo_episodes,
            ppo_updates=ppo_updates,
            eval_episodes=eval_episodes,
        )
        print("Full Training Pipeline Complete:", res)


def main() -> None:
    parser = argparse.ArgumentParser(description="ROYALE-MIND — Autonomous Real-Time Clash Royale AI")
    parser.add_argument("--mode", choices=["gui", "arena", "train", "server"], default="gui")
    parser.add_argument("--opponent", choices=["neural", "baseline", "ai_vs_ai", "local_2p"], default="neural")
    parser.add_argument("--strategy", choices=["balanced", "defensive", "offensive", "resource"], default="balanced")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--stage", choices=["full", "stage1", "stage2", "ppo", "eval"], default="full")
    parser.add_argument("--demo-episodes", type=int, default=40)
    parser.add_argument("--ppo-updates", type=int, default=24)
    parser.add_argument("--eval-episodes", type=int, default=6)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.mode == "train":
        run_cli_training(args.stage, args.demo_episodes, args.ppo_updates, args.eval_episodes)
        return

    if args.mode == "server":
        import uvicorn

        uvicorn.run("backend.main:app", host="127.0.0.1", port=args.port, reload=False)
        return

    app = RoyaleMindApp()
    if args.checkpoint:
        app.selected_checkpoint = args.checkpoint
    app.selected_strategy = args.strategy

    if args.mode == "arena":
        app.run_battle(args.opponent)
        app.renderer.close()
    else:
        app.run_menu_loop()


if __name__ == "__main__":
    main()
