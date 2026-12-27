"""Run is a data container for strategy arguments."""

from dataclasses import dataclass

import torch
from torch import nn

from veq.model import VQModel


@dataclass(frozen=True)
class Run(nn.Module):
    """Training run data container.

    Attributes:
        model: the vector quantization model as `VQModel`
        optimizer: optimizer method tailored to model as
                   `torch.optim.Optimizer`, or None if
                   heuristic model
    """

    model: VQModel
    optimizer: torch.optim.Optimizer | None
