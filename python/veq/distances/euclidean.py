"""Implementations of Euclidean Distances."""

import torch

from veq.distances.base import Distance


class EuclideanDistance(Distance):
    r"""Implementation of the Euclidean distance.

    The Euclidean distance is mathematically defined as

    .. math::

        d(\boldsymbol{x},\boldsymbol{y}) = \sqrt{\sum_{i=1}^n (x_i-y_i)^2}

    with :math:`\boldsymbol{x}, \boldsymbol{y} \in \mathbb{R}^n`.
    """

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Compute the Euclidean distance.

        The distance will be computed between datapoint(s) and the prototypes.

        Args:
            x: contains at least a datapoint, shape (batch, dim)
            w: contains all prototypes, shape (n_prototypes, dim)

        Returns:
            Distance matrix as a torch tensor, shape (batch, n_prototypes)
        """
        return torch.sqrt(SquaredEuclideanDistance()(x, w))

    def settings(self) -> dict[str, object]:
        """Returns settings of the component as dictionary."""
        return {}



class SquaredEuclideanDistance(Distance):
    r"""Implementation of the squared Euclidean distance.

    Similar to the Euclidean distance but without the root, i.e.
    if :math:`d_E` is the Euclidean distance, then the squared Euclidean distance
    is

    .. math::

        d(\boldsymbol{x}, \boldsymbol{y}) =
        d_E(\boldsymbol{x},\boldsymbol{y})^2 = \sum_{i=1}^n (x_i-y_i)^2

    for :math:`\boldsymbol{x}, \boldsymbol{y} \in \mathbb{R}^n`
    """

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Compute the squared Euclidean distance.

        The distance will be computed between datapoint(s) and the prototypes.

        Args:
            x: contains at least a datapoint, shape (batch, dim)
            w: contains all prototypes, shape (n_prototypes, dim)

        Returns:
            Distance matrix as a torch tensor, shape (batch, n_prototypes)
        """
        return torch.sum((x[:, None, :] - w[None, :, :]) ** 2, dim=-1)

    def settings(self) -> dict[str, object]:
        """Returns settings of the component as dictionary."""
        return {}

