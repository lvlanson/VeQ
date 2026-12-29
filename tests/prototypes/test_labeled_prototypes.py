"""Unittest for veq.protypes.labeled_prototypes"""

import pytest
import torch

from veq.prototypes.labeled_prototypes import LabeledPrototypes


def test_has_right_config():

    example = LabeledPrototypes({0: 2, 1: 1}, dim=3)
    config = example.config()

    assert config.cls == LabeledPrototypes
    assert config.settings == {
        "distribution": {0: 2, 1: 1},
        "dim": 3,
    }


@pytest.mark.parametrize("y", [[0, 1, 2, 1, 0], [0, 0, 2]])
def test_check_labels_accepts_labels_with_prototypes(y: list[int]):
    # the second case has no data point of class 1, which is fine
    prototypes = LabeledPrototypes({0: 2, 1: 1, 2: 1}, dim=3)

    prototypes.check_labels(torch.tensor(y))


@pytest.mark.parametrize(
    ("y", "missing"), [([0, 2, 1, 2], "[2]"), ([7, 0, 2, 1], "[2, 7]")]
)
def test_check_labels_names_labels_without_prototypes(y: list[int], missing: str):
    prototypes = LabeledPrototypes({0: 2, 1: 1}, dim=3)

    with pytest.raises(ValueError) as error:
        prototypes.check_labels(torch.tensor(y))

    assert f"no prototypes for the labels {missing}," in str(error.value)
