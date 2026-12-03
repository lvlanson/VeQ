"""Abstract base class of the competition."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class CompetitionResult:
    """CompetitionResult contains the result of a VQ competition.

    For different kinds of competitions the results can also be different. Some models
    will include the distances and prototype indices, while others can include more such
    as the ranks (e.g. Neural Gas). This dataclass will reflect the bare minimum a
    competition requires.

    Attributes:
        distances: for input x the distances for prototypes w
                   as torch.Tensor (batch, n_prototypes)
        winners: for input x the relevant prototypes w as torch.Tensor, (batch,)
    """

    distances: torch.Tensor
    winners: torch.Tensor


class Competition(nn.Module, ABC):
    """Competition abstracts the structure of VQ competitions.

    Across the different VQ models different competitions are utilized. In
    the processing pipeline they all share the same slot, with a similar
    approach, but minor differences. The interface will describe the bare
    minimum requirements for typing out a competition.
    """

    @abstractmethod
    def forward(self, distances: torch.Tensor) -> CompetitionResult:
        """Return the result of the competition.

        Args:
            distances: the distance matrix for some x and prototypes w
                       as torch.Tensor (batch, n_prototypes)
        """
