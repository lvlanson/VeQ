"""Implementations of Labeled Prototypes."""

import torch
from torch import nn
from typing_extensions import override

from veq.prototypes.base import Prototypes


class LabeledPrototypes(Prototypes):
    """Builds labeled Prototypes.

    Prototypes will be labeled according to their index in labels.

    Attributes:
        _distribution: dictionary with dict[class, number_of_prototypes]
        _dim: dimensionality of prototypes as `int`
    """

    def __init__(self, distribution: dict[int, int], dim: int) -> None:
        """Constructor for Labeledprototypes.

        Args:
            distribution: distribution for prototypes with
                          dict[class, number_of_prototypes]
            dim: dimensionality of prototypes
        """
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

        if self.positions.shape[0] != labels.shape[0]:
            raise ValueError(
                "The number of prototypes must match the number of prototype labels."
            )

    @override
    def forward(self) -> torch.Tensor:
        return self.positions

    def settings(self) -> dict[str, object]:
        """Returns settings of the component as dictionary."""
        return {"distribution": dict(self._distribution), "dim": self._dim}
