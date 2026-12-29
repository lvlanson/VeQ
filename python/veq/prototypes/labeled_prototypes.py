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

    labels: torch.Tensor  # registered as a buffer in `__init__`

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

    @override
    def forward(self) -> torch.Tensor:
        return self.positions

    def check_labels(self, y: torch.Tensor) -> None:
        """Checks that every label in `y` has at least one prototype.

        A label without a prototype makes the GLVQ loss `nan`. Call this once
        with all training labels before training. It is not meant for every
        batch, because it makes the CPU wait for the GPU.

        Args:
            y: labels of the training data as `torch.Tensor`. It can be on a
               different device than the prototypes.

        Raises:
            ValueError: if a label in `y` has no prototype. The message names
                all missing labels.
        """
        classes = torch.unique(y).to(self.labels.device)
        missing = classes[~torch.isin(classes, self.labels)]
        if missing.numel() > 0:
            raise ValueError(
                f"no prototypes for the labels {missing.tolist()}, "
                f"prototypes exist for the labels {self.labels.unique().tolist()}."
            )

    def settings(self) -> dict[str, object]:
        """Returns settings of the component as dictionary."""
        return {"distribution": self._distribution, "dim": self._dim}
