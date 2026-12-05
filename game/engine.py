"""Core deterministic simulation engine separated from rendering and RL training."""

import random
from typing import Any, Dict, List, Optional, Tuple, Union

from config.game_config import (
    CARD_DEFINITIONS,
    DOUBLE_ELIXIR_TIME,
    ELIXIR_BASE_RATE,
    MATCH_DURATION,
    MAX_ELIXIR,
    OVERTIME_DURATION,
    START_ELIXIR,
    TICK_DT,
    TOWER_POSITIONS,
)
from game.arena import (
    bin_to_canon_coords,
    canon_to_world,
    get_unlocked_pockets,
    is_legal_deployment_world,
    resolve_spawn_position,
    world_to_canon,
)
from game.cards import PlayerDeck
from game.combat import (
    cleanup_dead_and_effects,
    resolve_projectiles,
    resolve_tower_combat,
    resolve_troop_combat,
)
from game.state import (
    Action,
    CanonicalObservation,
    MatchState,
    PlayerState,
    Projectile,
    VisualEffect,
)
from game.towers import Tower
from game.troops import Troop, move_troops_step


class GameEngine:
    """Deterministic, headless-capable 2-player real-time Clash-style simulation engine."""

    def __init__(self, x_bins: int = 9, y_bins: int = 16, enable_tiebreaker: bool = True):
        self.x_bins = x_bins
        self.y_bins = y_bins
        self.enable_tiebreaker = enable_tiebreaker
        self.seed: Optional[int] = None
        self._rng = random.Random(0)
        self.state: MatchState = MatchState()
        self._renderer = None
        self.reset(seed=0)

    def reset(self, seed: Optional[int] = None) -> CanonicalObservation:
        """Reset the battlefield to a fresh deterministic match state."""
        if seed is None:
            seed = random.SystemRandom().randint(0, 2**31 - 1)
        self.seed = seed
        self._rng = random.Random(seed)

        players: Dict[int, PlayerState] = {}
        for pid in (0, 1):
            p_rng = random.Random(seed + pid * 1009 + 17)
            deck = PlayerDeck.from_seed(p_rng)
            pos = TOWER_POSITIONS[pid]
            towers = {
                "left_princess": Tower.create_princess(pid, "left_princess", *pos["left_princess"]),
                "right_princess": Tower.create_princess(pid, "right_princess", *pos["right_princess"]),
                "king": Tower.create_king(pid, *pos["king"]),
            }
            players[pid] = PlayerState(
                player_id=pid,
                elixir=START_ELIXIR,
                deck=deck,
                towers=towers,
            )

        self.state = MatchState(
            tick=0,
            elapsed_time=0.0,
            remaining_time=MATCH_DURATION,
            in_overtime=False,
            double_elixir=False,
            done=False,
            winner=None,
            end_reason="",
            players=players,
        )
        return self.get_state(0)

    def get_all_towers(self) -> List[Tower]:
        return list(self.state.players[0].towers.values()) + list(self.state.players[1].towers.values())

    def get_state(self, player_id: int = 0) -> CanonicalObservation:
        """Return standardized canonical observation from `player_id`'s bottom-up perspective."""
        p = self.state.players[player_id]
        ep = self.state.players[1 - player_id]

        def _pack_tower(tw: Tower) -> dict:
            cx, cy = world_to_canon(player_id, tw.x, tw.y)
            return {
                "tower_id": tw.tower_id,
                "role": tw.role,
                "x": cx,
                "y": cy,
                "hp": tw.hp,
                "max_hp": tw.max_hp,
                "hp_ratio": tw.hp_ratio,
                "alive": tw.alive,
                "active": tw.active,
                "radius": tw.radius,
            }

        def _pack_troop(tr: Troop) -> dict:
            cx, cy = world_to_canon(player_id, tr.x, tr.y)
            cvy = tr.vy if player_id == 0 else -tr.vy
            return {
                "entity_id": tr.entity_id,
                "card_id": tr.card_id,
                "card_index": CARD_DEFINITIONS[tr.card_id].index,
                "x": cx,
                "y": cy,
                "vx": tr.vx,
                "vy": cvy,
                "hp": tr.hp,
                "max_hp": tr.max_hp,
                "hp_ratio": tr.hp_ratio,
                "damage": tr.damage,
                "attack_range": tr.attack_range,
                "radius": tr.radius,
                "target_priority": tr.target_priority,
            }

        def _pack_proj(pr: Projectile) -> dict:
            cx, cy = world_to_canon(player_id, pr.x, pr.y)
            tx, ty = world_to_canon(player_id, pr.target_x, pr.target_y)
            return {
                "proj_id": pr.proj_id,
                "is_friendly": pr.player_id == player_id,
                "kind": pr.kind,
                "x": cx,
                "y": cy,
                "target_x": tx,
                "target_y": ty,
                "damage": pr.damage,
                "splash_radius": pr.splash_radius,
            }

        f_towers = [_pack_tower(tw) for tw in p.towers.values()]
        e_towers = [_pack_tower(tw) for tw in ep.towers.values()]
        f_troops = [_pack_troop(tr) for tr in self.state.troops if tr.player_id == player_id and tr.alive]
        e_troops = [_pack_troop(tr) for tr in self.state.troops if tr.player_id != player_id and tr.alive]
        projs = [_pack_proj(pr) for pr in self.state.projectiles]

        f_hp_total = sum(tw.hp for tw in p.towers.values())
        e_hp_total = sum(tw.hp for tw in ep.towers.values())

        return CanonicalObservation(
            player_id=player_id,
            tick=self.state.tick,
            elapsed_time=self.state.elapsed_time,
            remaining_time=self.state.remaining_time,
            in_overtime=self.state.in_overtime,
            double_elixir=self.state.double_elixir,
            done=self.state.done,
            winner=self.state.winner,
            elixir=p.elixir,
            hand_cards=list(p.deck.hand),
            next_card=p.deck.next_card,
            crowns=p.crowns,
            enemy_crowns=ep.crowns,
            friendly_towers=f_towers,
            enemy_towers=e_towers,
            friendly_troops=f_troops,
            enemy_troops=e_troops,
            projectiles=projs,
            unlocked_pockets=get_unlocked_pockets(ep.towers),
            friendly_tower_hp_total=f_hp_total,
            enemy_tower_hp_total=e_hp_total,
            elixir_spent=p.elixir_spent,
            elixir_wasted=p.elixir_wasted,
            tower_damage_dealt=p.tower_damage_dealt,
        )

    def _coerce_action(self, raw: Any) -> Action:
        if raw is None:
            return Action.wait()
        if isinstance(raw, Action):
            return raw
        if isinstance(raw, dict):
            return Action(
                action_type=int(raw.get("action_type", 0)),
                card_slot=int(raw.get("card_slot", 0)),
                x_bin=int(raw.get("x_bin", 0)),
                y_bin=int(raw.get("y_bin", 0)),
                world_x=raw.get("world_x"),
                world_y=raw.get("world_y"),
            )
        if hasattr(raw, "__len__") and len(raw) >= 4:
            return Action(
                action_type=int(raw[0]),
                card_slot=int(raw[1]),
                x_bin=int(raw[2]),
                y_bin=int(raw[3]),
            )
        raise ValueError(f"Unsupported action format: {raw!r}")

    def apply_action(self, player_id: int, raw_action: Any) -> bool:
        """Validate and apply a single player's action in the current tick."""
        if self.state.done:
            return False

        action = self._coerce_action(raw_action)
        if action.action_type == 0:
            return True

        player = self.state.players[player_id]
        enemy = self.state.players[1 - player_id]

        if action.card_slot < 0 or action.card_slot >= len(player.deck.hand):
            player.invalid_actions += 1
            return False

        card_id = player.deck.hand[action.card_slot]
        card = CARD_DEFINITIONS[card_id]

        if player.elixir + 1e-6 < float(card.elixir_cost):
            player.invalid_actions += 1
            return False

        if action.world_x is not None and action.world_y is not None:
            wx, wy = float(action.world_x), float(action.world_y)
        else:
            if not (0 <= action.x_bin < self.x_bins and 0 <= action.y_bin < self.y_bins):
                player.invalid_actions += 1
                return False
            cx, cy = bin_to_canon_coords(
                action.x_bin,
                action.y_bin,
                x_bins=self.x_bins,
                y_bins=self.y_bins,
                is_spell=(card.card_type == "spell"),
            )
            wx, wy = canon_to_world(player_id, cx, cy)

        all_towers = self.get_all_towers()
        if not is_legal_deployment_world(
            player_id=player_id,
            card_type=card.card_type,
            deployment_rule=card.deployment_rule,
            wx=wx,
            wy=wy,
            all_towers=all_towers,
            enemy_towers_by_role=enemy.towers,
        ):
            player.invalid_actions += 1
            return False

        # Execute card play
        player.elixir = max(0.0, player.elixir - float(card.elixir_cost))
        player.deck.play_slot(action.card_slot)
        player.cards_played += 1
        player.elixir_spent += float(card.elixir_cost)
        player.card_play_counts[card_id] = player.card_play_counts.get(card_id, 0) + 1

        cx_log, cy_log = world_to_canon(player_id, wx, wy)
        self.state.action_log.append(
            {
                "tick": self.state.tick,
                "time": round(self.state.elapsed_time, 2),
                "player_id": player_id,
                "card_id": card_id,
                "cost": card.elixir_cost,
                "world_x": round(wx, 2),
                "world_y": round(wy, 2),
                "canon_x": round(cx_log, 2),
                "canon_y": round(cy_log, 2),
            }
        )

        if card.card_type == "spell":
            king = player.towers["king"]
            start_x, start_y = king.x, king.y
            dist = max(0.1, ((wx - start_x) ** 2 + (wy - start_y) ** 2) ** 0.5)
            self.state.projectiles.append(
                Projectile(
                    proj_id=self.state.next_proj_id,
                    player_id=player_id,
                    kind="fireball",
                    x=start_x,
                    y=start_y,
                    start_x=start_x,
                    start_y=start_y,
                    target_x=wx,
                    target_y=wy,
                    speed=card.projectile_speed,
                    damage=card.damage,
                    splash_radius=card.splash_radius,
                    tower_damage_mult=card.tower_damage_mult,
                    knockback=card.knockback,
                    color=card.color_accent,
                    total_dist=dist,
                )
            )
            self.state.next_proj_id += 1
        else:
            y_dir = 1.0 if player_id == 0 else -1.0
            for dx, dy in card.spawn_offsets:
                sx, sy = resolve_spawn_position(player_id, wx + dx, wy + dy * y_dir, all_towers)
                troop = Troop.from_card(
                    entity_id=self.state.next_entity_id,
                    player_id=player_id,
                    card_def=card,
                    x=sx,
                    y=sy,
                )
                self.state.next_entity_id += 1
                self.state.troops.append(troop)
            self.state.effects.append(
                VisualEffect(
                    kind="spawn",
                    x=wx,
                    y=wy,
                    radius=1.0,
                    color=card.color_accent,
                    ttl=0.30,
                    max_ttl=0.30,
                )
            )

        return True

    def tick(self) -> None:
        """Advance the deterministic simulation by one fixed timestep (TICK_DT)."""
        if self.state.done:
            return

        # 1. Elixir regeneration
        rate = ELIXIR_BASE_RATE * (2.0 if self.state.double_elixir else 1.0)
        gain = rate * TICK_DT
        for pid in (0, 1):
            p = self.state.players[pid]
            new_elixir = p.elixir + gain
            if new_elixir > MAX_ELIXIR:
                p.elixir_wasted += new_elixir - MAX_ELIXIR
                p.elixir = MAX_ELIXIR
            else:
                p.elixir = new_elixir

        # 2. Troop targeting, steering, attacks, and movement
        resolve_troop_combat(self.state)
        move_troops_step(self.state.troops, self.get_all_towers(), TICK_DT)

        # 3. Tower targeting and firing
        resolve_tower_combat(self.state, TICK_DT)

        # 4. Projectile & spell travel/impact
        resolve_projectiles(self.state, TICK_DT)

        # 5. Cleanup dead units and visual timers
        cleanup_dead_and_effects(self.state, TICK_DT)

        # 6. Clocks and match termination
        self.state.tick += 1
        self.state.elapsed_time += TICK_DT
        self.state.remaining_time = max(0.0, self.state.remaining_time - TICK_DT)

        if not self.state.in_overtime and self.state.remaining_time <= DOUBLE_ELIXIR_TIME + 1e-6:
            self.state.double_elixir = True

        self._check_termination()

    def _check_termination(self) -> None:
        p0 = self.state.players[0]
        p1 = self.state.players[1]

        # King tower destruction wins immediately with 3 crowns
        if not p0.towers["king"].alive and not p1.towers["king"].alive:
            self.state.done = True
            self.state.winner = None
            self.state.end_reason = "mutual_king_destruction"
            return
        if not p1.towers["king"].alive:
            p0.crowns = 3
            self.state.done = True
            self.state.winner = 0
            self.state.end_reason = "king_destroyed"
            return
        if not p0.towers["king"].alive:
            p1.crowns = 3
            self.state.done = True
            self.state.winner = 1
            self.state.end_reason = "king_destroyed"
            return

        # Overtime sudden death on first crown difference
        if self.state.in_overtime and p0.crowns != p1.crowns:
            self.state.done = True
            self.state.winner = 0 if p0.crowns > p1.crowns else 1
            self.state.end_reason = "overtime_crown"
            return

        if self.state.remaining_time > 1e-6:
            return

        # End of regulation time -> check crowns or enter overtime
        if not self.state.in_overtime:
            if p0.crowns != p1.crowns:
                self.state.done = True
                self.state.winner = 0 if p0.crowns > p1.crowns else 1
                self.state.end_reason = "regulation_crowns"
                return
            self.state.in_overtime = True
            self.state.double_elixir = True
            self.state.remaining_time = OVERTIME_DURATION
            return

        # End of overtime -> tiebreaker or draw
        if self.enable_tiebreaker:
            p0_lowest = min((tw.hp_ratio for tw in p0.towers.values() if tw.alive), default=0.0)
            p1_lowest = min((tw.hp_ratio for tw in p1.towers.values() if tw.alive), default=0.0)
            if abs(p0_lowest - p1_lowest) > 1e-6:
                self.state.done = True
                self.state.winner = 0 if p0_lowest > p1_lowest else 1
                self.state.end_reason = "tiebreaker_lowest_tower"
                return
            p0_tot = sum(tw.hp for tw in p0.towers.values())
            p1_tot = sum(tw.hp for tw in p1.towers.values())
            if abs(p0_tot - p1_tot) > 1e-6:
                self.state.done = True
                self.state.winner = 0 if p0_tot > p1_tot else 1
                self.state.end_reason = "tiebreaker_total_hp"
                return

        self.state.done = True
        self.state.winner = None
        self.state.end_reason = "draw"

    def step(
        self,
        action: Union[None, Action, dict, Tuple[Any, Any]] = None,
        opponent_action: Any = None,
    ) -> Tuple[CanonicalObservation, dict]:
        """
        Apply action(s) and step the engine by 1 fixed tick.

        Accepts:
          - action={0: act0, 1: act1}
          - action=(act0, act1)
          - action=act0, opponent_action=act1
        """
        valid_0 = True
        valid_1 = True
        if isinstance(action, dict) and (0 in action or 1 in action):
            if 0 in action:
                valid_0 = self.apply_action(0, action[0])
            if 1 in action:
                valid_1 = self.apply_action(1, action[1])
        elif isinstance(action, tuple) and len(action) == 2 and not isinstance(action[0], int):
            valid_0 = self.apply_action(0, action[0])
            valid_1 = self.apply_action(1, action[1])
        else:
            if action is not None:
                valid_0 = self.apply_action(0, action)
            if opponent_action is not None:
                valid_1 = self.apply_action(1, opponent_action)

        self.tick()
        info = {
            "tick": self.state.tick,
            "done": self.state.done,
            "winner": self.state.winner,
            "end_reason": self.state.end_reason,
            "valid_p0": valid_0,
            "valid_p1": valid_1,
        }
        return self.get_state(0), info

    def render(self) -> None:
        """Lazily initialize Pygame renderer and draw the current match state."""
        if self._renderer is None:
            from game.renderer import ArenaRenderer

            self._renderer = ArenaRenderer()
        self._renderer.render_match(self)

    def close(self) -> None:
        """Release rendering resources if active."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
