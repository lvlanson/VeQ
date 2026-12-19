"""Unit tests for ClosestCorrectAndWrong."""

import torch
from torch.testing import assert_close

from veq.competitions.base import SupervisedCompetitionResult
from veq.competitions.closest import ClosestCorrectAndWrong
from veq.competitions.wta import WinnerTakesAll


def test_closest_correct_and_wrong_result() -> None:
    """Testing if results match expectated values."""

    distances = torch.Tensor([[0.5, 0.2, 0.9, 0.4]])
    y = torch.Tensor([1])
    prototypes_labels = torch.Tensor([0, 0, 1, 1])

    result = ClosestCorrectAndWrong()(distances, y, prototypes_labels)
    expected = SupervisedCompetitionResult(
        d_plus=torch.Tensor([0.4]),
        d_minus=torch.Tensor([0.2]),
        idx_plus=torch.Tensor([3]),
        idx_minus=torch.Tensor([1]),
    )

    assert assert_close(result.d_plus, expected.d_plus)
    assert assert_close(result.d_minus, expected.d_minus)
    assert assert_close(result.idx_plus, expected.idx_plus)
    assert assert_close(result.idx_minus, expected.idx_minus)


def test_closest_correct_and_wrong_batch_size() -> None:
    """Testing if batch size matches."""
    distances = torch.Tensor([[0.1, 0.5], [0.2, 0.6], [0.6, 0.1]])
    y = torch.Tensor([0, 0, 1])
    prototype_labels = torch.Tensor([0, 0, 1, 1])

    result = ClosestCorrectAndWrong()(distances, y, prototype_labels)

    assert result.d_plus.shape == (3,)
    assert result.d_minus.shape == (3,)
    assert result.idx_plus.shape == (3,)
    assert result.idx_minus.shape == (3,)


def test_closest_correct_and_wrong_inference() -> None:
    """Testing if inference rule returns correct type."""
    competition = ClosestCorrectAndWrong()

    assert isinstance(competition.inference_rule(), WinnerTakesAll)
