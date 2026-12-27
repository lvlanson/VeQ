r"""Implementation of the GLVQ Loss.

Generalized learning vector quantization (GLVQ), which is the first gradient
descent optimized version of the learning vector quantization (LVQ), was
introduced by Sato & Yamada in 1996. It considers the relative distance
    .. math::
        \mu(\boldsymbol{x}) = \frac{d^+ - d^-}{d^+ + d^-}
where :math:`d^+ = d(boldymbol{x}, \boldsymbol{w}^+)` with :math: `\boldsymbol{w}^+`
being the best matching prototype, i.e. the label of the data point matches the
class of the prototype (:math:`c(\bm{x}) = c(\bm{w})`), respectively :math:`d^-`
for the best non-matching prototype. By minimizing the relative distance we
yield the well known attraction an repulsion scheme.
"""

import torch
from typing_extensions import override

from veq.competitions.base import (
    Competition,
    SupervisedCompetition,
    SupervisedCompetitionResult,
    UnsupervisedCompetition,
)
from veq.competitions.closest import ClosestCorrectAndWrong
from veq.competitions.wta import WinnerTakesAll
from veq.losses.base import SupervisedLoss


class GLVQLoss(SupervisedLoss):
    r"""Implementation of the GLVQ Loss.

    The GLVQ loss computes the average sum over all relative distances, i.e.
    .. math::
        \mathcal{L}(X, W) = \frac{1}{|X|} \sum_{\boldsymbol{x} \in X}
        \mu(\boldsymbol{x})

    where :math:`\mu` is the relative distance with
    .. math::
        \mu(\boldsymbol{x}) = \frac{d^+ - d^-}{d^+ + d^-}
    """

    _competition: SupervisedCompetition

    def __init__(self, competition: SupervisedCompetition | None = None):
        """Constructor for GLVQLoss.

        Args:
            competition: optional argument for a SupervisedCompetition
        """
        super().__init__()
        self._competition = competition if competition else ClosestCorrectAndWrong()
        pass

    @property
    @override
    def competition(self) -> Competition:
        """Returns the competition used for computing the loss.

        Returns:
            competition used for the computing the loss as SupervisedCompetition
        """
        return self._competition

    def forward(
        self, distances: torch.Tensor, y: torch.Tensor, prototype_labels: torch.Tensor
    ) -> torch.Tensor:
        """Todo."""
        result: SupervisedCompetitionResult = self._competition(
            distances, y, prototype_labels
        )

        mu = (result.d_plus - result.d_minus) / (result.d_plus + result.d_minus)

        return mu.mean()

    @override
    def settings(self) -> dict:
        """Returns the settings of the loss for history recording.

        Returns:
            settings of the loss as dict dict[str, SuperVisedCompetition]
        """
        return {"competition": self._competition}

    @override
    def inference_rule(self) -> UnsupervisedCompetition:
        return WinnerTakesAll()
