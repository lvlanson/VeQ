"""Implementation of the ClosestCorrectAndWrong Competition."""

from torch import torch
from typing_extensions import override

from veq.competitions.base import (
    SupervisedCompetition,
    SupervisedCompetitionResult,
    UnsupervisedCompetition,
)
from veq.competitions.wta import WinnerTakesAll


class ClosestCorrectAndWrong(SupervisedCompetition):
    """Implementation of the GLVQ winner determination.

    Gerenalized Learning Vector Quantization (GLVQ) was introduced by
    Sato & Yamada in 1996. Before, Learning Vector Quantization (LVQ)
    models optimized by a heuristic scheme, where Sato and Yamada
    equipped the learning procedure with a differentiable loss function
    such that stochastic gradient descent could be utilized on GLVQ.
    """

    @override
    def forward(
        self, distances: torch.Tensor, y: torch.Tensor, prototype_labels: torch.Tensor
    ) -> SupervisedCompetitionResult:
        r"""Computes the GLVQ competition result (best matching and non-matching).

        GLVQ uses the relative distance for its loss function, i.e.
        .. math::
            \mu(\boldsymbol{x}) = \frac{d^+ - d^-}{d^+ + d^-}

        where d⁺ is the distance :math:`d(\boldsymbol{x}, \boldsymbol{w}^+)` where
        *w*⁺ is the best matching prototype, i.e. the label of *x* matches with the
        label of *y*. Analogously d⁻ is the distance for the best non-matching prototype

        Args:
            distances: distance tensor as torch.Tensor (batch, n_prototypes)
            y: labels for the respective data of the batch as torch.Tensor
               (batch,)
            prototype_labels: label distribution of the prototypes (n_prototypes,)

        Returns:
            Result of the competition as SupervisedCompetitionResult containing:
                - distances of the best matching prototypes (n_batch,)
                - distances of the best non-matching prototypes (n_batch,)
                - indices of the best matching prototypes (n_batch,)
                - indices of the best non-matching prototypes (n_batch,)

        Raises:
            ValueError: If a batch label has no matching prototype or no
                prototype with a different label.
        """
        # y = [0,1,1]     - y[:, None] = [[0], [1], [1]]
        # p_l = [0,0,1,2] - p_l[None,:] = [[0,0,1,2]]
        # comparing y to p_l broadcasts to
        # [[0,0,0,0]        [[0,0,1,2],
        #  [1,1,1,1]    ==   [0,0,1,2],
        #  [1,1,1,1]]        [0,0,1,2]]
        correct = y[:, None] == prototype_labels[None, :]

        missing = ~correct.any(dim=1)
        if missing.any():
            labels = y[missing].unique().tolist()
            raise ValueError(f"No matching prototype for labels {labels}")
        if correct.all(dim=1).any():
            raise ValueError("No non-matching prototype for the batch label")

        inf = torch.inf
        # if for torch.Tensor.min dim is passed, indices will be returned
        d_plus, idx_plus = distances.masked_fill(~correct, inf).min(dim=1)
        d_minus, idx_minus = distances.masked_fill(correct, inf).min(dim=1)

        return SupervisedCompetitionResult(
            d_plus=d_plus, d_minus=d_minus, idx_plus=idx_plus, idx_minus=idx_minus
        )

    @override
    def inference_rule(self) -> UnsupervisedCompetition:
        """Returns WinnerTakesAll as inference rule."""
        return WinnerTakesAll()

    def settings(self) -> dict[str, object]:
        """Returns settings of the component as dictionary."""
        return {}
