"""Strategy implementations in how models are optimized."""

from veq.training.run import Run
from veq.training.strategy import GradientStrategy, Strategy, SupervisedGradientStrategy

__all__ = ["GradientStrategy", "Run", "Strategy", "SupervisedGradientStrategy"]
