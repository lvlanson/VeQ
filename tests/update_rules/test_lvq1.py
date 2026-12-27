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


def test_movement_with_lr():
    """Testing LVQ1Rule movement with a learning rate."""
    # initialisation
    lr = 0.1
    positions = torch.tensor([[0.1, 0.5], [1.0, 1.0]])
    prototype_labels = torch.tensor([0, 1])
    x = torch.tensor([[0.8, 0.6]])
    distances = SquaredEuclideanDistance()(x, positions)
    expected = torch.Tensor([[0.5, 0.2]])
    torch.testing.assert_close(distances, expected)

    # wrong prototype is closest
    y_wrong = torch.Tensor([0])
    updates = LVQ1Rule()(x, positions, distances, y_wrong, prototype_labels)
    positions_new = positions + lr * updates
    distances_new = SquaredEuclideanDistance()(x, positions_new)
    expected = torch.Tensor([[0.5000, 0.2420]])
    torch.testing.assert_close(
        distances_new, expected
    )  # the prototype moved by the expected amount

    assert distances_new[0, 1] > distances[0, 1]  # is actually closer
    torch.testing.assert_close(
        distances_new[0, 0], distances[0, 0]
    )  # the other prototype did not move

    # correct prototype is closest
    y_correct = torch.Tensor([1])
    updates = LVQ1Rule()(x, positions, distances, y_correct, prototype_labels)
    positions_new = positions + lr * updates
    distances_new = SquaredEuclideanDistance()(x, positions_new)
    expected = torch.Tensor([[0.5000, 0.1620]])
    torch.testing.assert_close(
        distances_new, expected
    )  # the prototype moved by the expected amount

    assert distances_new[0, 1] < distances[0, 1]  # is actually closer
    torch.testing.assert_close(
        distances_new[0, 0], distances[0, 0]
    )  # the other prototype did not move


def test_positions_unchanged():
    """Positions does not change after calling the LVQ1Rule."""
    positions_old = torch.tensor([[0.1, 0.5], [1.0, 1.0]])
    positions_new = positions_old
    prototype_labels = torch.tensor([0, 1])
    x = torch.tensor([[0.8, 0.6], [1.0, 0.8]])  # dim??? same labels as datapoints
    y = torch.Tensor([1, 1])
    distances = SquaredEuclideanDistance()(x, positions_old)
    LVQ1Rule()(x, positions_old, distances, y, prototype_labels)
    assert torch.equal(positions_old, positions_new)
