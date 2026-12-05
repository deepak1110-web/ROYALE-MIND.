"""Hybrid AI combining Neural Actor-Critic, MCTS lookahead, Opponent Modeling & Heuristics."""

import copy
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from agent.action_mask import compute_action_masks_from_obs
from agent.actor_critic import ActorCriticAgent
from agent.encoder import ObservationEncoder
from config.game_config import ARENA_WIDTH, CARD_DEFINITIONS
from config.model_config import ModelConfig
from game.engine import GameEngine
from game.state import Action, CanonicalObservation


class OpponentModeler:
    """Tracks opponent card cycle, estimated elixir, and preferred attack lane."""

    def __init__(self):
        self.observed_cards: List[str] = []
        self.estimated_elixir: float = 5.0
        self.left_plays: int = 0
        self.right_plays: int = 0
        self._last_tick: int = 0

    def reset(self) -> None:
        self.observed_cards.clear()
        self.estimated_elixir = 5.0
        self.left_plays = 0
        self.right_plays = 0
        self._last_tick = 0

    def update(self, obs: CanonicalObservation, enemy_card_played: Optional[str] = None, play_x: Optional[float] = None) -> dict:
        dt = max(0.0, (obs.tick - self._last_tick) * 0.05)
        self._last_tick = obs.tick
        rate = (1.0 / 2.8) * (2.0 if obs.double_elixir else 1.0)
        self.estimated_elixir = min(10.0, self.estimated_elixir + dt * rate)

        if enemy_card_played and enemy_card_played in CARD_DEFINITIONS:
            self.estimated_elixir = max(0.0, self.estimated_elixir - CARD_DEFINITIONS[enemy_card_played].elixir_cost)
            self.observed_cards.append(enemy_card_played)
            if len(self.observed_cards) > 16:
                self.observed_cards.pop(0)
            if play_x is not None:
                if play_x < ARENA_WIDTH * 0.5:
                    self.left_plays += 1
                else:
                    self.right_plays += 1

        preferred_lane = "left" if self.left_plays >= self.right_plays else "right"
        return {
            "estimated_enemy_elixir": round(self.estimated_elixir, 2),
            "preferred_lane": preferred_lane,
            "recent_cards": list(self.observed_cards[-4:]),
        }


def evaluate_board_heuristic(obs: CanonicalObservation) -> float:
    """Tactical board evaluation combining tower HP delta, troop value, and lane threats."""
    tower_diff = (obs.enemy_tower_hp_total - obs.friendly_tower_hp_total) * -1.0  # positive = advantage
    # Wait: friendly HP minus enemy HP!
    hp_adv = (obs.friendly_tower_hp_total - obs.enemy_tower_hp_total) / 1000.0
    crown_adv = (obs.crowns - obs.enemy_crowns) * 2.5
    f_army = sum(t["hp"] / 400.0 for t in obs.friendly_troops)
    e_army = sum(t["hp"] / 400.0 for t in obs.enemy_troops)
    return float(hp_adv + crown_adv + 0.35 * (f_army - e_army))


class HybridMCTSPlanner:
    """
    Combines Neural Policy/Value priors with fast shallow Monte Carlo Tree Search
    rollouts on cloned GameEngine states to refine critical deployment decisions.
    """

    def __init__(
        self,
        agent: Optional[ActorCriticAgent] = None,
        rollout_horizon_ticks: int = 30,
        num_candidates: int = 5,
    ):
        self.cfg = agent.config if agent else ModelConfig()
        self.agent = agent or ActorCriticAgent(self.cfg)
        self.encoder = ObservationEncoder(self.cfg)
        self.opponent_modeler = OpponentModeler()
        self.rollout_horizon_ticks = rollout_horizon_ticks
        self.num_candidates = num_candidates

    def select_action(
        self,
        engine: GameEngine,
        player_id: int = 1,
    ) -> Tuple[Action, dict]:
        """Evaluate candidate actions via neural prior + forward simulation lookahead."""
        obs = engine.get_state(player_id)
        opp_stats = self.opponent_modeler.update(obs)
        encoded = self.encoder.encode(obs)
        masks = compute_action_masks_from_obs(obs, self.cfg)

        # Sample candidate actions from neural policy (including WAIT)
        candidates: List[Action] = [Action.wait()]
        for i in range(self.num_candidates):
            act, _lp, _val, _lat = self.agent.act(encoded, masks, deterministic=(i == 0))
            if act not in candidates:
                candidates.append(act)

        best_action = candidates[0]
        best_score = -1e9
        candidate_scores: List[dict] = []

        for cand in candidates:
            sim = copy.deepcopy(engine)
            sim.apply_action(player_id, cand)
            for _ in range(self.rollout_horizon_ticks):
                if sim.state.done:
                    break
                sim.tick()

            post_obs = sim.get_state(player_id)
            post_enc = self.encoder.encode(post_obs)
            post_masks = compute_action_masks_from_obs(post_obs, self.cfg)
            _, _, net_val, _ = self.agent.act(post_enc, post_masks, deterministic=True)
            heur = evaluate_board_heuristic(post_obs)
            score = 0.65 * net_val + 0.35 * heur

            candidate_scores.append({"action_type": cand.action_type, "slot": cand.card_slot, "score": round(score, 4)})
            if score > best_score:
                best_score = score
                best_action = cand

        return best_action, {
            "best_score": round(best_score, 4),
            "candidates": candidate_scores,
            "opponent_model": opp_stats,
        }
