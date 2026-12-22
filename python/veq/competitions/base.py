"""Abstract base class of the competition."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass

import torch

from veq.component import Component


@dataclass(frozen=True)
class CompetitionResult:
    """CompetitionResult contains the result of a VQ competition.

    For different kinds of competitions the results can also be different. Some models
    will include the distances and prototype indices, while others can include more such
    as the ranks (e.g. Neural Gas). This dataclass will reflect the bare minimum a
    competition requires.

    Attributes:
        distances:  for input x the distances for prototypes w
                    as torch.Tensor (batch, n_prototypes)
        winners:    for input x the relevant prototypes w as torch.Tensor, (batch,)
    """

    distances: torch.Tensor
    winners: torch.Tensor


@dataclass(frozen=True)
class SupervisedCompetitionResult:
    """SupervisedCompetitionResult for labelled VQ competitions.

    In the most basic vector quantized classifiers a competition will give
    the best matching and best non-matching prototype as a result of the
    competition. For the optimization we require d_plus and d_minus, where
    d_plus is the distance of the best matching prototype and d_minus the
    distance of the best non-matching prototype. To assign the update to
    the winning prototypes the indices will be returned aswell.

    Attributes:
        d_plus:     distance of best matching prototype and input x as
                    `torch.Tensor`
        d_minus:    distance of the best non-matching prototype and
                    input x as `torch.Tensor`
        idx_plus:   indices of the the prototypes corresponding to
                    d_plus as `torch.Tensor`
        idx_minus:  indices of the prototypes corresponding to
                    d_minus as `torch.Tensor`
    """

    d_plus: torch.Tensor
    d_minus: torch.Tensor
    idx_plus: torch.Tensor
    idx_minus: torch.Tensor


class Competition(Component):
    """Competition abstracts the structure of VQ competitions.

    Across the different VQ models different competitions are utilized. In
    the processing pipeline they all share the same slot, with a similar
    approach, but minor differences. The interface will describe the bare
    minimum requirements for typing out a competition.
    """


class SupervisedCompetition(Competition):
    """Abstraction branch of competition for supervised competitions."""

    @abstractmethod
    def forward(
        self, distances: torch.Tensor, y: torch.Tensor, prototype_labels: torch.Tensor
    ) -> SupervisedCompetitionResult:
        """Forward pass of the learning rule during the training.

        Args:
            distances: distance tensor as `torch.Tensor`
            y: labels for the respective data of the batch as `torch.Tensor`
            prototype_labels: label distribution of the prototypes as `torch.Tensor`
        """

    @abstractmethod
    def inference_rule(self) -> UnsupervisedCompetition:
        """Learning rule used in the inference stage."""


class UnsupervisedCompetition(Competition):
    """Abstraction branch of competition for unsupervised competitions."""

    @abstractmethod
    def forward(
        self,
        distances: torch.Tensor,
    ) -> CompetitionResult:
        """Forward pass of the learning rule during the training stage.

        Args:
            distances: distance tensor as `torch.Tensor`
        """

    def inference_rule(self) -> UnsupervisedCompetition:
        """Inference rule of unsupervised competition algorithm.

        In unsupervised competition, this is the same learning rule as in
        the training stage.
        """
        return self
