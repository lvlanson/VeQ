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

from veq.competitions.base import Competition, SupervisedCompetition
from veq.losses.base import SupervisedLoss


class GLVQLoss(SupervisedLoss):
    """Todo."""

    _competition: Competition

    def __init__(self, competition: SupervisedCompetition | None = None):
        """Todo."""
        # self._competition = competition if competition else ClosestCorrectAndWrong()
        pass

    @property
    @override
    def competition(self) -> Competition:
        """Todo."""
        return self._competition

    def forward(
        self, distances: torch.Tensor, prototype_labels: torch.Tensor
    ) -> torch.Tensor:
        """Todo."""
        # result = self.competition(
        #     distances,
        # )

        return torch.Tensor([])
