"""VeQ: vector quantization for PyTorch."""

from veq._core import hello_from_bin
from veq.component import Component, ComponentConfig

__all__ = ["Component", "ComponentConfig"]


def hello() -> str:
    """Return a greeting.

    Return:
        A greeting string produced by ``vec._core``.
    """
    return hello_from_bin()
