"""Unified multi-stage training orchestrator (Stages 1..5)."""

import json
from pathlib import Path
from typing import Callable, Dict, Optional

from config.model_config import ModelConfig, get_device_info
from config.training_config import TrainingConfig
from agent.actor_critic import ActorCriticAgent
from agent.checkpoint import save_checkpoint
from training.demonstrations import generate_demonstrations
from training.evaluate import evaluate_policy
from training.imitation import train_imitation
from training.ppo import train_ppo


class TrainingOrchestrator:
    """Coordinates Stage 1..5 training, evaluation, and artifact saving."""

    def __init__(
        self,
        model_config: Optional[ModelConfig] = None,
        training_config: Optional[TrainingConfig] = None,
    ):
        self.mcfg = model_config or ModelConfig()
        self.tcfg = training_config or TrainingConfig()
        Path(self.tcfg.checkpoints_dir).mkdir(parents=True, exist_ok=True)
        Path(self.tcfg.logs_dir).mkdir(parents=True, exist_ok=True)
        Path(self.tcfg.datasets_dir).mkdir(parents=True, exist_ok=True)

    def run_stage1_random_baseline(self, episodes_per_opponent: int = 4) -> Dict[str, object]:
        """Stage 1: Evaluate randomly initialized neural network against baselines."""
        random_agent = ActorCriticAgent(model_config=self.mcfg)
        random_agent.metadata = {"training_stage": "untrained", "note": "Stage 1 random baseline"}
        save_checkpoint(random_agent, Path(self.tcfg.checkpoints_dir) / "stage1_random.pt")
        report = evaluate_policy(
            agent=random_agent,
            opponents=["balanced", "defensive", "offensive"],
            episodes_per_opponent=episodes_per_opponent,
            seed_base=self.tcfg.eval_seed_base,
            model_config=self.mcfg,
            training_config=self.tcfg,
            save_report_path=Path(self.tcfg.logs_dir) / "stage1_random_eval.json",
        )
        return report

    def run_stage2_imitation(
        self,
        demo_episodes: Optional[int] = None,
        metrics_callback: Optional[Callable[[dict], None]] = None,
        stop_flag: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, object]:
        """Stage 2: Generate teacher demonstrations and train imitation policy."""
        n_ep = demo_episodes if demo_episodes is not None else self.tcfg.demo_episodes
        demo_summary = generate_demonstrations(
            num_episodes=n_ep,
            output_path=self.tcfg.demo_dataset_path,
            seed=self.tcfg.seed,
            decision_ticks=self.tcfg.decision_interval_ticks,
            model_config=self.mcfg,
        )
        imit_res = train_imitation(
            dataset_path=self.tcfg.demo_dataset_path,
            checkpoint_out=Path(self.tcfg.checkpoints_dir) / "imitation_best.pt",
            training_config=self.tcfg,
            model_config=self.mcfg,
            metrics_callback=metrics_callback,
            stop_flag=stop_flag,
        )
        eval_res = evaluate_policy(
            checkpoint_path=Path(self.tcfg.checkpoints_dir) / "imitation_best.pt",
            opponents=["random", "balanced", "defensive", "offensive"],
            episodes_per_opponent=4,
            seed_base=self.tcfg.eval_seed_base,
            model_config=self.mcfg,
            training_config=self.tcfg,
            save_report_path=Path(self.tcfg.logs_dir) / "stage2_imitation_eval.json",
        )
        return {
            "demonstrations": demo_summary,
            "imitation": imit_res,
            "evaluation": eval_res,
        }

    def run_stage3_4_ppo(
        self,
        total_updates: Optional[int] = None,
        use_self_play: bool = True,
        init_checkpoint: Optional[str | Path] = "checkpoints/imitation_best.pt",
        metrics_callback: Optional[Callable[[dict], None]] = None,
        pause_check: Optional[Callable[[], None]] = None,
        stop_flag: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, object]:
        """Stage 3 & 4: PPO RL training with optional Self-Play opponent pool."""
        return train_ppo(
            total_updates=total_updates,
            init_checkpoint=init_checkpoint,
            use_self_play=use_self_play,
            training_config=self.tcfg,
            model_config=self.mcfg,
            metrics_callback=metrics_callback,
            pause_check=pause_check,
            stop_flag=stop_flag,
        )

    def run_stage5_evaluation(
        self,
        checkpoint_path: str | Path = "checkpoints/ppo_best.pt",
        episodes_per_opponent: Optional[int] = None,
    ) -> Dict[str, object]:
        """Stage 5: Held-out comprehensive evaluation suite."""
        n_ep = episodes_per_opponent if episodes_per_opponent is not None else self.tcfg.eval_episodes_per_opponent
        opps = ["random", "defensive", "offensive", "balanced", "resource"]
        imit_ckpt = Path(self.tcfg.checkpoints_dir) / "imitation_best.pt"
        if imit_ckpt.exists():
            opps.append(str(imit_ckpt))
        return evaluate_policy(
            checkpoint_path=checkpoint_path,
            opponents=opps,
            episodes_per_opponent=n_ep,
            seed_base=self.tcfg.eval_seed_base,
            model_config=self.mcfg,
            training_config=self.tcfg,
            save_report_path=Path(self.tcfg.logs_dir) / "stage5_final_eval.json",
        )

    def run_full_pipeline(
        self,
        demo_episodes: int = 40,
        ppo_updates: int = 24,
        eval_episodes: int = 6,
    ) -> Dict[str, object]:
        """Run Stages 1 through 5 sequentially and record complete comparison report."""
        hw = get_device_info()
        s1 = self.run_stage1_random_baseline(episodes_per_opponent=max(3, eval_episodes // 2))
        s2 = self.run_stage2_imitation(demo_episodes=demo_episodes)
        s3 = self.run_stage3_4_ppo(
            total_updates=ppo_updates,
            use_self_play=True,
            init_checkpoint=Path(self.tcfg.checkpoints_dir) / "imitation_best.pt",
        )
        best_ckpt = Path(self.tcfg.checkpoints_dir) / "ppo_best.pt"
        if not best_ckpt.exists():
            best_ckpt = Path(self.tcfg.checkpoints_dir) / "ppo_latest.pt"
        s5 = self.run_stage5_evaluation(checkpoint_path=best_ckpt, episodes_per_opponent=eval_episodes)

        summary = {
            "hardware": hw,
            "stage1_random_win_rate": s1["win_rate"],
            "stage2_imitation_win_rate": s2["evaluation"]["win_rate"],
            "stage4_ppo_best_win_rate": s3["best_win_rate"],
            "stage5_final_win_rate": s5["win_rate"],
            "stage5_report": s5,
        }
        (Path(self.tcfg.logs_dir) / "full_pipeline_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary
