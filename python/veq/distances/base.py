"""Contains abstractions for distances."""

from abc import ABC, abstractmethod
from veq.component import Component

import torch
from torch import nn


class Distance(Component):
    """Abstract class of a general distance slot."""

    @abstractmethod
    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Abstract method for computing the distance.

        The distance will be computed between datapoint(s) and the prototypes.

        Args:
            x: contains at least a datapoint, shape (batch, dim)
            w: contains all prototypes, shape (n_prototypes, dim)

        Returns:
            Distance matrix as a torch tensor, shape (batch, n_prototypes)
        """
