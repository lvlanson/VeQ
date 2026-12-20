"""All Winner-Takes-All (WTA) competitions."""

import torch
from typing_extensions import override

from veq.competitions.base import CompetitionResult, UnsupervisedCompetition


class WinnerTakesAll(UnsupervisedCompetition):
    """Implementation of the winner takes all (WTA) competition."""

    @override
    def forward(self, distances: torch.Tensor) -> CompetitionResult:
        """Forward pass of the WTA competition.

        Given a tensor of distances (batch, n_prototypes) the forward
        pass returns the result of the competition, containing the
        distances and winning indices.

        Args:
            distances: tensor of distances for each batch (batch, n_prototypes).

        Returns:
            result of the Competition as CompetitionResult containing distances
            and winning indicies.
        """
        return CompetitionResult(
            distances=distances, winners=torch.argmin(distances, dim=1)
        )

    def settings(self) -> dict[str, object]:
        """Returns settings of the component as dictionary."""
        return {}
