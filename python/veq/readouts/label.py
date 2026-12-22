"""Concrete `ReadOut` for crisp class labels."""

import torch
from typing_extensions import override

from veq.competitions.base import CompetitionResult
from veq.readouts.base import ReadOut


class WinnerLabel(ReadOut):
    """Returns the labels of the winners of the competition.

    Vector quantizers use competitions for training and inference, though
    they can differ in how they compute the result of such competition.
    `WinnerLabel` returns the labels of the closest prototypes with respect to
    the competition.
    """

    @override
    def forward(
        self, result: CompetitionResult, prototype_labels: torch.Tensor
    ) -> torch.Tensor:
        """Processing the `CompetitionResult` to output winning labels.

        Args:
            result: a `CompetitionResult` containing the distances and winning indices
                    as `result.distances` and `result.winners`

            prototype_labels: contains the corresponding prototype labels to the
                               prototype `Torch.tensor`, such that winning indices
                               will correspond to the `prototype_labels`.

        Returns:
            the labels of the winning prototypes of the competition.
        """
        return prototype_labels[result.winners]

    @override
    def settings(self) -> dict[str, object]:
        """WinnerLabel holds no settings, so empty return."""
        return {}
