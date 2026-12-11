"""Unittest for veq.competitions.base"""

# import dataclasses
#
# import pytest
# import torch
#
# from veq.competitions.base import CompetitionResult, SupervisedCompetitionResult
#
#
# def test_competition_result_is_frozen() -> None:
#     res = CompetitionResult(
#         distances=torch.zeros(2, 3),
#         winners=torch.zeros(2, dtype=torch.long),
#     )
#     with pytest.raises(dataclasses.FrozenInstanceError):
#         res.winners = torch.ones(2, dtype=torch.long)
#
#
# def test_supervised_competition_result() -> None:
#     res = SupervisedCompetitionResult(
#         d_plus=torch.zeros(2, 3),
#         d_minus=torch.zeros(2, 3),
#         idx_plus=torch.zeros(2, dtype=torch.long),
#         idx_minus=torch.zeros(2, dtype=torch.long),
#     )
#
#     with pytest.raises(dataclasses.FrozenInstanceError):
#         res.idx_plus = torch.ones(2, dtype=torch.long)
