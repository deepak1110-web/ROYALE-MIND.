"""Live web-playable and web-spectatable battle session for FastAPI + Phaser 3 UI."""

import math
import threading
import time
from typing import Dict, Optional

from agent.inference import RealTimeAIPlayer
from backend.database import BattleDatabase
from config.game_config import CARD_DEFINITIONS, TICK_DT
from game.arena import get_unlocked_pockets
from game.engine import GameEngine
from game.state import Action
from training.teacher import make_teacher


class LiveBattleSession:
    """Thread-safe real-time GameEngine runner streamed to the Phaser 3 Battle Arena."""

    def __init__(self, db: Optional[BattleDatabase] = None):
        self._lock = threading.Lock()
        self.db = db or BattleDatabase()
        self.engine = GameEngine()
        self._recorded_current_match = False
        self.active = False
        self.paused = False
        self.speed: float = 1.0
        self.mode = "neural"  # "neural" | "baseline" | "ai_vs_ai"
        self.strategy = "balanced"
        self.opponent_label = "Idle"
        self.is_neural = False
        self.is_trained = False
        self.ai_p0: Optional[RealTimeAIPlayer] = None
        self.ai_p1: Optional[RealTimeAIPlayer] = None
        self.baseline_opp = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._prev_troop_hp: Dict[int, float] = {}

    def start(
        self,
        mode: str = "neural",
        strategy: str = "balanced",
        checkpoint_path: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> dict:
        self.stop()
        with self._lock:
            self.engine.reset(seed=seed)
            self.mode = mode
            self.strategy = strategy
            self.paused = False
            self._recorded_current_match = False
            self._prev_troop_hp.clear()
            self.ai_p0 = None
            self.ai_p1 = None
            self.baseline_opp = None

            if mode == "neural":
                self.ai_p1 = RealTimeAIPlayer(
                    checkpoint_path=checkpoint_path,
                    decision_interval=0.45,
                    auto_discover_checkpoint=(checkpoint_path is None),
                )
                self.opponent_label = self.ai_p1.checkpoint_label
                self.is_neural = True
                self.is_trained = self.ai_p1.is_trained
            elif mode == "ai_vs_ai":
                self.ai_p0 = RealTimeAIPlayer(
                    checkpoint_path=checkpoint_path,
                    decision_interval=0.45,
                    auto_discover_checkpoint=(checkpoint_path is None),
                )
                self.baseline_opp = make_teacher(strategy, seed=777)
                self.opponent_label = self.baseline_opp.label
                self.is_neural = True
                self.is_trained = self.ai_p0.is_trained
            else:
                self.baseline_opp = make_teacher(strategy, seed=42)
                self.opponent_label = self.baseline_opp.label
                self.is_neural = False
                self.is_trained = False

            self._stop_event.clear()
            self.active = True
            self._thread = threading.Thread(target=self._loop, name="WebBattleLoop", daemon=True)
            self._thread.start()

        return self.serialize_state()

    def pause(self) -> dict:
        with self._lock:
            if self.active:
                self.paused = True
            return self._serialize_unlocked()

    def resume(self) -> dict:
        with self._lock:
            self.paused = False
            return self._serialize_unlocked()

    def set_speed(self, speed: float) -> dict:
        with self._lock:
            self.speed = max(0.5, min(2.5, float(speed)))
            if self.ai_p0 is not None:
                self.ai_p0.decision_interval = max(0.18, 0.45 / self.speed)
            if self.ai_p1 is not None:
                self.ai_p1.decision_interval = max(0.18, 0.45 / self.speed)
            return self._serialize_unlocked()

    def _loop(self) -> None:
        last_t = time.perf_counter()
        acc = 0.0
        opp_timer = 0.0
        while not self._stop_event.is_set():
            now = time.perf_counter()
            raw_dt = min(0.1, now - last_t)
            last_t = now

            with self._lock:
                if self.paused:
                    pass
                elif not self.engine.state.done:
                    dt = raw_dt * self.speed
                    acc += dt
                    opp_timer += dt

                    if self.ai_p0 is not None:
                        act0 = self.ai_p0.maybe_request_and_poll(self.engine.get_state(0), now)
                        if act0.action_type == 1:
                            self.engine.apply_action(0, act0)
                    if self.ai_p1 is not None:
                        act1 = self.ai_p1.maybe_request_and_poll(self.engine.get_state(1), now)
                        if act1.action_type == 1:
                            self.engine.apply_action(1, act1)
                    elif self.baseline_opp is not None and opp_timer >= 0.45:
                        opp_timer = 0.0
                        act1 = self.baseline_opp(self.engine.get_state(1), self.engine, 1)
                        if act1.action_type == 1:
                            self.engine.apply_action(1, act1)

                    while acc >= TICK_DT and not self.engine.state.done:
                        self.engine.tick()
                        acc -= TICK_DT
                else:
                    if not self._recorded_current_match:
                        self._recorded_current_match = True
                        st = self.engine.state
                        p0, p1 = st.players[0], st.players[1]
                        self.db.record_match(
                            mode=self.mode,
                            opponent_label=self.opponent_label,
                            winner=st.winner,
                            end_reason=st.end_reason,
                            duration_sec=st.elapsed_time,
                            player_crowns=p0.crowns,
                            opponent_crowns=p1.crowns,
                            player_tower_dmg=p0.tower_damage_dealt,
                            opponent_tower_dmg=p1.tower_damage_dealt,
                            player_elixir_spent=p0.elixir_spent,
                            opponent_elixir_spent=p1.elixir_spent,
                        )
                    self.active = False
                    break

            time.sleep(0.02)

    def apply_human_action(self, card_slot: int, world_x: float, world_y: float) -> dict:
        with self._lock:
            if self.engine.state.done:
                return {"accepted": False, "reason": "Match finished"}
            if self.paused:
                return {"accepted": False, "reason": "Match is paused"}
            ok = self.engine.apply_action(
                0,
                Action(action_type=1, card_slot=card_slot, world_x=world_x, world_y=world_y),
            )
            return {"accepted": ok, "state": self._serialize_unlocked()}

    def _serialize_unlocked(self) -> dict:
        st = self.engine.state
        p0, p1 = st.players[0], st.players[1]
        ai_status = None
        if self.ai_p1 is not None:
            ai_status = self.ai_p1.get_status()
        elif self.ai_p0 is not None:
            ai_status = self.ai_p0.get_status()

        troop_list = []
        next_hp_map: Dict[int, float] = {}
        for tr in st.troops:
            if not tr.alive:
                continue
            prev_hp = self._prev_troop_hp.get(tr.entity_id, tr.hp)
            recently_hit = tr.hp < prev_hp - 0.1
            next_hp_map[tr.entity_id] = tr.hp

            moving = math.hypot(tr.vx, tr.vy) > 0.05
            if tr.attack_anim > 0.35:
                anim_state = "attack"
            elif moving:
                anim_state = "walk"
            else:
                anim_state = "idle"

            troop_list.append(
                {
                    "entity_id": tr.entity_id,
                    "player_id": tr.player_id,
                    "card_id": tr.card_id,
                    "x": round(tr.x, 2),
                    "y": round(tr.y, 2),
                    "vx": round(tr.vx, 2),
                    "vy": round(tr.vy, 2),
                    "facing_angle": round(tr.facing_angle, 2),
                    "hp": round(tr.hp, 1),
                    "max_hp": tr.max_hp,
                    "hp_ratio": round(tr.hp_ratio, 3),
                    "radius": tr.radius,
                    "attack_anim": round(tr.attack_anim, 2),
                    "anim_state": anim_state,
                    "recently_hit": recently_hit,
                }
            )
        self._prev_troop_hp = next_hp_map

        left_pocket, right_pocket = get_unlocked_pockets(p1.towers)

        return {
            "active": self.active,
            "paused": self.paused,
            "speed": self.speed,
            "mode": self.mode,
            "opponent_label": self.opponent_label,
            "is_neural": self.is_neural,
            "is_trained": self.is_trained,
            "tick": st.tick,
            "elapsed_time": round(st.elapsed_time, 2),
            "remaining_time": round(st.remaining_time, 2),
            "in_overtime": st.in_overtime,
            "double_elixir": st.double_elixir,
            "done": st.done,
            "winner": st.winner,
            "end_reason": st.end_reason,
            "unlocked_pockets": [left_pocket, right_pocket],
            "player": {
                "elixir": round(p0.elixir, 2),
                "crowns": p0.crowns,
                "hand": [
                    {
                        "slot": idx,
                        "card_id": cid,
                        "name": CARD_DEFINITIONS[cid].name,
                        "cost": CARD_DEFINITIONS[cid].elixir_cost,
                        "role": CARD_DEFINITIONS[cid].role_tag,
                        "card_type": CARD_DEFINITIONS[cid].card_type,
                        "splash_radius": CARD_DEFINITIONS[cid].splash_radius,
                    }
                    for idx, cid in enumerate(p0.deck.hand)
                ],
                "next_card": {
                    "card_id": p0.deck.next_card,
                    "name": CARD_DEFINITIONS[p0.deck.next_card].name,
                    "cost": CARD_DEFINITIONS[p0.deck.next_card].elixir_cost,
                },
                "tower_damage_dealt": round(p0.tower_damage_dealt, 1),
                "elixir_spent": round(p0.elixir_spent, 1),
                "elixir_wasted": round(p0.elixir_wasted, 1),
                "card_play_counts": dict(p0.card_play_counts),
            },
            "opponent": {
                "elixir": round(p1.elixir, 2),
                "crowns": p1.crowns,
                "tower_damage_dealt": round(p1.tower_damage_dealt, 1),
                "elixir_spent": round(p1.elixir_spent, 1),
                "card_play_counts": dict(p1.card_play_counts),
            },
            "towers": [
                {
                    "tower_id": tw.tower_id,
                    "player_id": tw.player_id,
                    "role": tw.role,
                    "x": tw.x,
                    "y": tw.y,
                    "hp": round(tw.hp, 1),
                    "max_hp": tw.max_hp,
                    "hp_ratio": round(tw.hp_ratio, 3),
                    "alive": tw.alive,
                    "active": tw.active,
                    "radius": tw.radius,
                }
                for tw in self.engine.get_all_towers()
            ],
            "troops": troop_list,
            "projectiles": [
                {
                    "proj_id": pr.proj_id,
                    "player_id": pr.player_id,
                    "kind": pr.kind,
                    "x": round(pr.x, 2),
                    "y": round(pr.y, 2),
                    "start_x": round(pr.start_x, 2),
                    "start_y": round(pr.start_y, 2),
                    "target_x": round(pr.target_x, 2),
                    "target_y": round(pr.target_y, 2),
                    "progress": round(pr.progress, 3),
                }
                for pr in st.projectiles
            ],
            "effects": [
                {
                    "kind": ef.kind,
                    "x": round(ef.x, 2),
                    "y": round(ef.y, 2),
                    "radius": ef.radius,
                    "ttl": round(ef.ttl, 3),
                    "max_ttl": ef.max_ttl,
                }
                for ef in st.effects
            ],
            "action_log": list(st.action_log[-30:]),
            "ai_status": ai_status,
        }

    def serialize_state(self) -> dict:
        with self._lock:
            return self._serialize_unlocked()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        with self._lock:
            self.active = False
            self.paused = False
            if self.ai_p0 is not None:
                self.ai_p0.close()
                self.ai_p0 = None
            if self.ai_p1 is not None:
                self.ai_p1.close()
                self.ai_p1 = None
