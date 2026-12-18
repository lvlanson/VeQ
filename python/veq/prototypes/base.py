"""Implementation of the prototype abstract class."""

from abc import ABC, abstractmethod
from veq.component import Component
import torch
from torch import nn


class Prototypes(Component):
    """Abstract class of a prototype."""

    @property
    def n_prototypes(self) -> int:
        """Property read-only for the number of prototypes."""
        return self().shape[0]

    @property
    def dim(self) -> int:
        """Property read-only for the dimension of a prototype."""
        return self().shape[1]

    @abstractmethod
    def forward(self) -> torch.Tensor:
        """Return the Tensor of the prototype positions, shape (n_prototypes, dim)."""
