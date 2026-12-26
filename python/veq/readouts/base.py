"""Base abstraction class of `ReadOut`."""

from abc import ABC, abstractmethod

import torch

from veq.competitions.base import CompetitionResult
from veq.component import Component


class ReadOut(Component, ABC):
    """Abstraction of a general readout for predictions."""

    @abstractmethod
    def forward(
        self, result: CompetitionResult, prototype_labels: torch.Tensor
    ) -> torch.Tensor:
        """Takes a `CompetitionResult` and returns the prediction."""
