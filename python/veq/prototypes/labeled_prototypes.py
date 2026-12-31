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
        classes, counts = torch.tensor(data=[*distribution.items()]).T

        labels = torch.repeat_interleave(classes, counts)

        self.register_buffer(name="labels", tensor=labels)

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

    def check_labels(self, y_train: torch.Tensor):
        """Helper method for checking that all prototype labels exist.

        This method provides an easy check if all labels of the dataset have a
        correspondingly labeled prototype available.

        currently when initializing prototypes with a distribution dictionary, some
        labels of the dataset might be missing. This can cause issues in the supervised
        competition, since the provided data labels will be matched against the labels
        of the prototypes. If labels of the prototypes are missing, we get distance
        matrices where complete columns are infinity, which will cause issues during
        optimization.

        Raises:
            ValueError: if a label is missing in the prototypes this error is raised

        """
        classes, _ = torch.tensor(data=[*self._distribution.items()])
        c = classes.unique()
        y = y_train.unique()
        missing = y[~torch.isin(y, c)].unique()
        if torch.any(missing):
            raise ValueError(f"""labels are missing for prototypes, expected a label
            for {y},but only {c} were initialized.""")
