"""Unit tests for ClosestCorrectAndWrong."""

import pytest
import torch
from torch.testing import assert_close

from veq.competitions.base import SupervisedCompetitionResult
from veq.competitions.closest import ClosestCorrectAndWrong
from veq.competitions.wta import WinnerTakesAll


def test_closest_correct_and_wrong_result() -> None:
    """Testing if results match expectated values."""

    distances = torch.tensor([[0.5, 0.2, 0.9, 0.4]])
    y = torch.tensor([1])
    prototypes_labels = torch.tensor([0, 0, 1, 1])

    result = ClosestCorrectAndWrong()(distances, y, prototypes_labels)
    expected = SupervisedCompetitionResult(
        d_plus=torch.tensor([0.4]),
        d_minus=torch.tensor([0.2]),
        idx_plus=torch.tensor([3]),
        idx_minus=torch.tensor([1]),
    )

    assert_close(result.d_plus, expected.d_plus)
    assert_close(result.d_minus, expected.d_minus)
    assert_close(result.idx_plus, expected.idx_plus)
    assert_close(result.idx_minus, expected.idx_minus)


def test_closest_correct_and_wrong_batch_size() -> None:
    """Testing if batch size matches."""
    distances = torch.tensor([[0.1, 0.5], [0.2, 0.6], [0.6, 0.1]])
    y = torch.tensor([0, 0, 1])
    prototype_labels = torch.tensor([0, 1])

    result = ClosestCorrectAndWrong()(distances, y, prototype_labels)

    assert result.d_plus.shape == (3,)
    assert result.d_minus.shape == (3,)
    assert result.idx_plus.shape == (3,)
    assert result.idx_minus.shape == (3,)


def test_closest_correct_and_wrong_inference() -> None:
    """Testing if inference rule returns correct type."""
    competition = ClosestCorrectAndWrong()

    assert isinstance(competition.inference_rule(), WinnerTakesAll)


@pytest.mark.parametrize("labels", [[7], [0, 7], [7, 9, 7]])
def test_missing_matching_prototypes(labels: list[int]) -> None:
    distances = torch.zeros((len(labels), 3))

    with pytest.raises(ValueError, match="No matching prototype") as error:
        ClosestCorrectAndWrong()(
            distances, torch.tensor(labels), torch.tensor([0, 0, 1])
        )

    assert str(sorted(set(labels) - {0, 1})) in str(error.value)


def test_missing_non_matching_prototype() -> None:
    with pytest.raises(ValueError, match="No non-matching prototype"):
        ClosestCorrectAndWrong()(
            torch.tensor([[0.2, 0.5]]), torch.tensor([1]), torch.tensor([1, 1])
        )


def test_prototype_label_absent_from_batch() -> None:
    result = ClosestCorrectAndWrong()(
        torch.tensor([[0.4, 0.3, 0.2]]), torch.tensor([0]), torch.tensor([0, 1, 2])
    )

    assert_close(result.d_plus, torch.tensor([0.4]))
    assert_close(result.d_minus, torch.tensor([0.2]))
