"""VeQ: Vector Quantization for PyTorch."""

from veq._core import hello_from_bin
from veq.component import Component, ComponentConfig
from veq.model import VQModel
from veq.training import GradientStrategy, Run, Strategy, SupervisedGradientStrategy

__all__ = [
    "Component",
    "ComponentConfig",
    "GradientStrategy",
    "Run",
    "Strategy",
    "SupervisedGradientStrategy",
    "VQModel",
]


def hello() -> str:
    """Return a greeting.

    Return:
        A greeting string produced by ``vec._core``.
    """
    return hello_from_bin()
