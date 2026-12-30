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
        Note, naturally autograd will give the square root of 0 a derivative of
        infinity, which will turn into nan and can crash the program. Therefore,
        any 0 distance will be cast to 1 when taking the square root, and only
        then will be casted back to 0 for return.

        Args:
            x: contains at least a datapoint, shape (batch, dim)
            w: contains all prototypes, shape (n_prototypes, dim)

        Returns:
            Distance matrix as a torch tensor, shape (batch, n_prototypes)
        """
        # compute squared euclidean distance
        squared = SquaredEuclideanDistance()(x, w)

        # find distances which are 0
        null = squared == 0

        # derivative square root of 0 is inf, therefore mask all zeros with 1
        # take square root, then replace with 0 again, then derivative will be a
        # number again
        return squared.masked_fill(null, 1.0).sqrt().masked_fill(null, 0.0)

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
