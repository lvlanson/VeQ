"""Implementations of Labeled Prototypes."""

import torch
from torch import nn
from typing_extensions import override

from veq.prototypes.base import Prototypes


class LabeledPrototypes(Prototypes):
    """Builds labeled Prototypes.

    Prototypes will be labeled according to their index in labels.
    """

    def __init__(self, distribution: dict[int, int], dim: int) -> None:
        super().__init__()

        # create a shallow copy
        self._distribution = dict(distribution)
        self._dim = dim

        if not distribution or min(distribution.values()) <= 0:
            raise ValueError(
                f"""Invalid distribution configuration for prototypes passed.
                Received distribution={distribution}"""
            )

        # labels
        classes, counts = torch.tensor([*distribution.items()]).T

        labels = torch.repeat_interleave(classes, counts)

        self.register_buffer("labels", labels)

        # positions
        num = int(counts.sum())
        self.positions = nn.Parameter(data=torch.rand(num, dim))

    @override
    def forward(self) -> torch.Tensor:
        return self.positions

    def settings(self) -> dict[str, object]:
        """Returns settings of the component as dictionary."""
        return {"distribution": self._distribution, "dim": self._dim}
