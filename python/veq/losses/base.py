"""Base abstraction classes for the loss."""

from abc import ABC, abstractmethod

import torch

from veq.competitions.base import Competition, UnsupervisedCompetition
from veq.component import Component


class Loss(Component):
    """Loss is the abstract base class for any gradient descent method.

    Attributes:
        competition: contains the competition rule related to the loss.
    """

    @property
    @abstractmethod
    def competition(self) -> Competition:
        """Competition rule related to the loss."""

    @abstractmethod
    def inference_rule(self) -> UnsupervisedCompetition:
        """Return the competition rule used in loss.

        Returns:
            competition rule from the loss as `Competition`
        """


class UnsupervisedLoss(Loss, ABC):
    """Unsupervised loss, computing the loss without labels."""

    @abstractmethod
    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """Compute the loss from the distances computed by the competition rule.

        Args:
            distances: distances for some input tensor x to all prototypes as
                       `torch.Tensor` (batch, n_prototyes)

        Returns:
            the loss for each prototype with respect to the distances as
            `torch.Tensor` (batch, n_prototypes)
        """


class SupervisedLoss(Loss, ABC):
    """Supervised loss, computing the loss with full label information."""

    @abstractmethod
    def forward(
        self, distances: torch.Tensor, y: torch.Tensor, prototype_labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute the loss for prototypes with respect to the distances and labels.

        Args:
            distances: distances for some input tensor x to all prototypes
                       with respect to the label information as `torch.Tensor`
                       (batch, n_prototyes)

            y: labels of batch of data points used for optimization step as
               `torch.Tensor` (batch, )

            prototype_labels: label information for each prototype to compute
                              loss according to classification problem as `torch.Tensor`
                              (n_prototypes, )
        """
