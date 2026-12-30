"""Unittest for veq.competitions.base"""

import pytest
import torch

from veq.competitions.base import (
    CompetitionResult,
    SupervisedCompetition,
    SupervisedCompetitionResult,
    UnsupervisedCompetition,
)
from veq.competitions.closest import ClosestCorrectAndWrong
from veq.competitions.wta import WinnerTakesAll


class DummyUnsupervised(UnsupervisedCompetition):
    def __init__(self, dim: int = 3):
        super().__init__()

    def forward(
        self,
        distances: torch.Tensor,
    ) -> CompetitionResult:
        distances = torch.ones(3)
        winners = torch.ones(3)
        return CompetitionResult(distances, winners)

    def inference_rule(self) -> UnsupervisedCompetition:
        """Inference rule of unsupervised competition algorithm."""
        return self

    def settings(self) -> dict[str, object]:
        """Returns settings of the component as dictionary."""
        return {}


class DummySupervised(SupervisedCompetition):
    def __init__(self, dim: int = 3):
        super().__init__()

    def forward(
        self, distances: torch.Tensor, y: torch.Tensor, prototype_labels: torch.Tensor
    ) -> SupervisedCompetitionResult:
        """Forward pass of the learning rule during the training."""
        d_plus = torch.ones(1)
        d_minus = torch.ones(1)
        idx_plus = torch.ones(1)
        idx_minus = torch.ones(1)
        return SupervisedCompetitionResult(d_plus, d_minus, idx_plus, idx_minus)

    def settings(self) -> dict[str, object]:
        """Returns settings of the component as dictionary."""
        return {}


def test_unsupervised_self():
    competition = DummyUnsupervised()
    assert competition.inference_rule() is competition


def test_missing_method():
    with pytest.raises(TypeError, match="inference_rule"):
        DummySupervised()  # pyright: ignore[reportAbstractUsage]


def test_winner_takes_all_forward():
    competition = WinnerTakesAll()
    distances = torch.Tensor(
        [
            [0.5, 0.2],
            [0.1, 0.7],
        ]
    )
    result = competition.forward(distances)
    assert isinstance(result, CompetitionResult)
    torch.testing.assert_close(result.distances, distances)
    torch.testing.assert_close(result.winners, torch.tensor([1, 0]))


def test_closest_forward():
    competition = ClosestCorrectAndWrong()
    distances = torch.Tensor([[0.5, 0.2, 0.8, 0.6], [0.1, 0.7, 0.4, 0.3]])
    y = torch.Tensor([0, 1])
    prototype_labels = torch.Tensor([0, 0, 1, 2])
    result = competition.forward(distances, y, prototype_labels)

    assert isinstance(result, SupervisedCompetitionResult)
    torch.testing.assert_close(result.d_plus, torch.tensor([0.2, 0.4]))
    torch.testing.assert_close(result.d_minus, torch.tensor([0.6, 0.1]))
    torch.testing.assert_close(result.idx_plus, torch.tensor([1, 2]))
    torch.testing.assert_close(result.idx_minus, torch.tensor([3, 0]))


test_missing_method()
