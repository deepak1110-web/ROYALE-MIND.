"""Training hyperparameters for Stage 1..5 (Random, Imitation, PPO, Self-Play, Eval)."""

from dataclasses import dataclass


@dataclass
class TrainingConfig:
    """Hyperparameters and paths for the multi-stage ROYALE-MIND training pipeline."""

    # Decision cadence during simulation
    decision_interval_ticks: int = 10  # AI acts every 0.50 seconds (10 ticks @ 20 Hz)
    seed: int = 42

    # Stage 1: Random baseline evaluation
    stage1_eval_episodes: int = 12

    # Stage 2: Teacher demonstrations & imitation learning
    demo_episodes: int = 48
    demo_dataset_path: str = "datasets/teacher_demos.npz"
    imitation_epochs: int = 18
    imitation_batch_size: int = 256
    imitation_lr: float = 1e-3
    imitation_value_coef: float = 0.25

    # Stage 3: PPO reinforcement learning
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ppo_clip: float = 0.2
    entropy_coef: float = 0.015
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    rollout_steps: int = 2048
    minibatch_size: int = 256
    ppo_epochs: int = 4
    total_ppo_updates: int = 40
    target_kl: float = 0.05

    # Stage 4: Self-play opponent pool
    self_play_snapshot_interval: int = 5
    max_pool_checkpoints: int = 10
    self_play_mix_latest_prob: float = 0.30
    self_play_mix_past_prob: float = 0.35
    self_play_mix_imitation_prob: float = 0.15
    self_play_mix_scripted_prob: float = 0.20

    # Stage 5: Held-out evaluation
    eval_episodes_per_opponent: int = 10
    eval_seed_base: int = 90000

    # Directories
    checkpoints_dir: str = "checkpoints"
    logs_dir: str = "logs"
    datasets_dir: str = "datasets"
