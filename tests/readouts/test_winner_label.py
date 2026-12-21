"""Unittests for the `WinnerLabel`"""

import torch
from torch.testing import assert_close

from veq.competitions.base import CompetitionResult
from veq.readouts import WinnerLabel


def test_prediction() -> None:
    """Testing output for a WinnerTakesAll competition result."""
    distances = torch.zeros(1)
    prototype_labels = torch.tensor([0, 0, 1, 1])
    winners = torch.tensor([1, 3, 0])
    result = CompetitionResult(distances=distances, winners=winners)
    winners = WinnerLabel()(result, prototype_labels)

    expected = torch.tensor([0, 1, 0])
    assert_close(winners, expected)


def test_empty_prediction() -> None:
    """Empty batch returns empty predictions."""

    distances = torch.zeros(1)
    prototype_labels = torch.tensor([0, 0, 1, 1])
    winners = torch.tensor([], dtype=torch.int)
    result = CompetitionResult(distances=distances, winners=winners)
    winners = WinnerLabel()(result, prototype_labels)

    expected = torch.tensor([], dtype=torch.int64)

    assert_close(winners, expected)
