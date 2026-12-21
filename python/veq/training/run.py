"""Docstring."""

from dataclasses import dataclass

import torch
from torch import nn


class VQModel:
    """Placeholder until implemented REMOVE."""


@dataclass(frozen=True)
class Run(nn.Module):
    """Docstring."""

    model: VQModel
    optimizer: torch.optim.Optimizer
