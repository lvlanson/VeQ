"""Strategy implementations in how models are optimized."""

from veq.training.run import Run, start_run
from veq.training.strategy import GradientStrategy, Strategy, SupervisedGradientStrategy
from veq.training.trainer import Trainer

__all__ = [
    "GradientStrategy",
    "Run",
    "Strategy",
    "SupervisedGradientStrategy",
    "Trainer",
    "start_run",
]
