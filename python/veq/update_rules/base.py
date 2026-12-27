"""Update rules for supervised and unsupervised non-gradient algorithms."""

from abc import abstractmethod

import torch

from veq.competitions.base import UnsupervisedCompetition
from veq.component import Component


class UpdateRule(Component):
    """General update rule component.

    Fit for possibly unsupervised learning without a gradient-like update.
    """

    @abstractmethod
    def inference_rule(self) -> UnsupervisedCompetition:
        """The rule for the inference phase."""


class SupervisedUpdateRule(UpdateRule):
    """Update rule for heuristic but supervised non-gradient algorithms.

    Applicable to the likes of LVQ1.
    """

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,  # (batch, dim)
        positions: torch.Tensor,  # (n_prototypes, dim)
        distances: torch.Tensor,  # (batch, n_prototypes)
        y: torch.Tensor,  # (batch,)
        prototype_labels: torch.Tensor,  # (n_prototypes,)
    ) -> torch.Tensor:
        """Update rule for the training phase."""
