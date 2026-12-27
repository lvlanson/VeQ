"""Kohonen's LVQ1."""

import torch

from veq.competitions.base import CompetitionResult
from veq.competitions.wta import WinnerTakesAll
from veq.update_rules.base import SupervisedUpdateRule


class LVQ1Rule(SupervisedUpdateRule):
    """LVQ1 algorithm."""

    def __init__(self):
        super().__init__()
        self._competition = WinnerTakesAll()

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        distances: torch.Tensor,
        y: torch.Tensor,
        prototype_labels: torch.Tensor,
    ):
        """LVQ1 prototype training phase rule.

        Args:
            x: datapoints as (batch, dim)
            positions: prototype positions as (n_prototypes, dim)
            distances: distances between prototype positions
            and datapoints as (batch, n_prototypes)
            y: datapoint labels as (batch,)
            prototype_labels: prototype labels as (n_prototypes,)

        Returns:
            updates: the tensor of update magnitudes and directions as `torch.Tensor`
        """
        batch_size, dim = x.shape
        n_prototypes = positions.shape[0]
        if y.shape != (batch_size,):
            raise ValueError("y must contain one label per datapoint")
        if prototype_labels.shape != (n_prototypes,):
            raise ValueError("prototype_labels must contain one label per prototype")
        if positions.shape[1] != dim:
            raise ValueError("x and positions must have the same feature dimension")
        result: CompetitionResult = self._competition(distances)
        winners = result.winners

        d_winner = distances.gather(1, result.winners[:, None]).squeeze(1)
        matches = prototype_labels[winners] == y
        sign = torch.ones_like(d_winner)
        sign = sign.masked_fill_(~matches, -1)
        movement = sign * (x - positions[winners])
        updates = torch.zeros_like(positions)
        updates.index_add_(0, winners, movement)
        return updates

    def inference_rule(self):
        """Rule for the inference phase.

        In LVQ1, this reduces to WinnerTakesAll.
        """
        return self._competition

    def settings(self):
        """Returns settings of the LVQ1 component as a dictionary."""
        return {}
