"""Stage 4: Self-play opponent pool preventing policy collapse against a single mirror."""

import copy
from pathlib import Path
import random
from typing import Callable, List, Optional, Tuple

import torch

from config.model_config import ModelConfig
from config.training_config import TrainingConfig
from agent.action_mask import compute_action_masks_from_obs
from agent.actor_critic import ActorCriticAgent
from agent.checkpoint import load_checkpoint, save_checkpoint
from agent.encoder import ObservationEncoder
from game.state import Action, CanonicalObservation
from training.teacher import make_teacher


class NeuralOpponentWrapper:
    """Wraps a frozen ActorCriticAgent snapshot as a callable match opponent."""

    def __init__(self, agent: ActorCriticAgent, label: str, deterministic: bool = False):
        self.agent = agent
        self.encoder = ObservationEncoder(agent.config)
        self.label = label
        self.deterministic = deterministic

    def __call__(self, obs: CanonicalObservation, engine=None, player_id: int = 1) -> Action:
        encoded = self.encoder.encode(obs)
        masks = compute_action_masks_from_obs(obs, self.agent.config)
        action, _lp, _val, _lat = self.agent.act(encoded, masks, deterministic=self.deterministic)
        return action


class SelfPlayPool:
    """
    Maintains a diverse pool of opponents:
      - Random & scripted baselines (balanced, defensive, offensive, resource)
      - Imitation-trained checkpoint (if available)
      - Historical PPO snapshots
      - Latest snapshot copy of the current policy
    """

    def __init__(
        self,
        pool_dir: str | Path = "checkpoints/pool",
        model_config: Optional[ModelConfig] = None,
        training_config: Optional[TrainingConfig] = None,
        seed: int = 42,
    ):
        self.pool_dir = Path(pool_dir)
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        self.mcfg = model_config or ModelConfig()
        self.tcfg = training_config or TrainingConfig()
        self.rng = random.Random(seed)
        self.snapshot_paths: List[Path] = sorted(self.pool_dir.glob("*.pt"))
        self._cached_latest: Optional[ActorCriticAgent] = None

    def register_snapshot(self, agent: ActorCriticAgent, tag: str) -> Path:
        """Save a frozen snapshot of `agent` into the historical pool."""
        path = self.pool_dir / f"{tag}.pt"
        save_checkpoint(agent, path)
        if path not in self.snapshot_paths:
            self.snapshot_paths.append(path)
        # Keep pool bounded to avoid unbounded disk growth
        while len(self.snapshot_paths) > self.tcfg.max_pool_checkpoints:
            oldest = self.snapshot_paths.pop(0)
            try:
                if oldest.exists():
                    oldest.unlink()
            except OSError:
                pass
        return path

    def update_latest_copy(self, live_agent: ActorCriticAgent) -> None:
        """Clone current weights into a detached inference copy for self-play."""
        if self._cached_latest is None:
            self._cached_latest = ActorCriticAgent(model_config=live_agent.config, device=str(live_agent.device))
        self._cached_latest.network.load_state_dict(copy.deepcopy(live_agent.network.state_dict()))
        self._cached_latest.network.eval()

    def sample_opponent(
        self,
        live_agent: ActorCriticAgent,
        imitation_ckpt: Optional[str | Path] = "checkpoints/imitation_best.pt",
    ) -> Tuple[str, Callable[[CanonicalObservation, object, int], Action]]:
        """Sample an opponent from the mixed curriculum pool."""
        roll = self.rng.random()

        p_latest = self.tcfg.self_play_mix_latest_prob
        p_past = self.tcfg.self_play_mix_past_prob
        p_imit = self.tcfg.self_play_mix_imitation_prob

        if roll < p_latest:
            self.update_latest_copy(live_agent)
            return "self_play_latest", NeuralOpponentWrapper(self._cached_latest, "Self-Play (Latest)")

        if roll < p_latest + p_past and self.snapshot_paths:
            chosen = self.rng.choice(self.snapshot_paths)
            try:
                opp_agent = load_checkpoint(chosen, device=str(live_agent.device))
                return f"pool:{chosen.stem}", NeuralOpponentWrapper(opp_agent, f"Pool ({chosen.stem})")
            except Exception:
                pass

        if roll < p_latest + p_past + p_imit and imitation_ckpt is not None and Path(imitation_ckpt).exists():
            try:
                imit_agent = load_checkpoint(imitation_ckpt, device=str(live_agent.device))
                return "imitation", NeuralOpponentWrapper(imit_agent, "Imitation Policy")
            except Exception:
                pass

        # Scripted baseline or random mix
        strat = self.rng.choice(["balanced", "defensive", "offensive", "resource", "random"])
        teacher = make_teacher(strat, seed=self.rng.randint(1, 10**6), model_config=self.mcfg)
        return f"baseline:{strat}", teacher
