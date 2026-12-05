"""ROYALE-MIND learning, teacher, evaluation, and self-play package."""

from training.demonstrations import generate_demonstrations
from training.evaluate import evaluate_policy
from training.imitation import train_imitation
from training.ppo import train_ppo
from training.rollout import RolloutBuffer
from training.self_play import NeuralOpponentWrapper, SelfPlayPool
from training.teacher import (
    BalancedTeacher,
    DefensiveTeacher,
    OffensiveTeacher,
    RandomLegalPolicy,
    ResourceTeacher,
    TeacherPolicy,
    make_teacher,
)
from training.trainer import TrainingOrchestrator

__all__ = [
    "BalancedTeacher",
    "DefensiveTeacher",
    "NeuralOpponentWrapper",
    "OffensiveTeacher",
    "RandomLegalPolicy",
    "ResourceTeacher",
    "RolloutBuffer",
    "SelfPlayPool",
    "TeacherPolicy",
    "TrainingOrchestrator",
    "evaluate_policy",
    "generate_demonstrations",
    "make_teacher",
    "train_imitation",
    "train_ppo",
]
