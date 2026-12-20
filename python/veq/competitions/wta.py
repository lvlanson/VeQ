"""All Winner-Takes-All (WTA) competitions."""

import torch
from typing_extensions import override

from veq.competitions.base import Competition, CompetitionResult


class WinnerTakesAll(Competition):
    """pass."""

    @override
    def forward(self, distances: torch.Tensor) -> CompetitionResult:
        return CompetitionResult(
            distances=distances, winners=torch.argmin(distances, dim=1)
        )

    def settings(self) -> dict[str, object]:
        """Returns settings of the component as dictionary."""
        return {}
