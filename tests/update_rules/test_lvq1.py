"""Unittests for LVQ1Rule."""

import torch

from veq.competitions.wta import WinnerTakesAll
from veq.distances.euclidean import SquaredEuclideanDistance
from veq.update_rules.lvq1 import LVQ1Rule


def test_correct_update_one():
    """Testing LVQ1Rule for one datapoint and two prototypes."""
    positions = torch.tensor([[0.1, 0.5], [1.0, 1.0]])
    prototype_labels = torch.tensor([0, 1])
    x = torch.tensor([[0.8, 0.6]])
    y = torch.Tensor([1])
    distances = SquaredEuclideanDistance()(x, positions)
    loss = LVQ1Rule()(x, positions, distances, y, prototype_labels)
    expected = torch.Tensor([[0.0, 0.0], [-0.2, -0.4]])
    torch.testing.assert_close(loss, expected)


def test_correct_updates_several():
    """Testing LVQ1Rule for two datapoints and two prototypes."""
    positions = torch.tensor([[0.1, 0.5], [1.0, 1.0]])
    prototype_labels = torch.tensor([0, 1])
    x = torch.tensor([[0.8, 0.6], [1.0, 0.8]])  # dim??? same labels as datapoints
    y = torch.Tensor([1, 1])
    distances = SquaredEuclideanDistance()(x, positions)
    loss = LVQ1Rule()(x, positions, distances, y, prototype_labels)
    expected = torch.Tensor([[0.0, 0.0], [-0.2, -0.6]])
    torch.testing.assert_close(loss, expected)


def test_lvq1loss_inference_rule() -> None:
    """Testing LVQ1Loss standard returns WTA as inference rule."""

    assert isinstance(LVQ1Rule().inference_rule(), WinnerTakesAll)


test_lvq1loss_inference_rule()
test_correct_update_one()
test_correct_updates_several()
