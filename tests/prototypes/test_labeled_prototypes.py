"""Unittest for veq.protypes.labeled_prototypes"""

import pytest
import torch

from veq.prototypes.labeled_prototypes import LabeledPrototypes


def test_has_right_config():

    example = LabeledPrototypes(distribution={0: 2, 1: 1}, dim=3)
    config = example.config()

    assert config.cls == LabeledPrototypes
    assert config.settings == {
        "distribution": {0: 2, 1: 1},
        "dim": 3,
    }


def test_check_labels():
    """Checking that LabeledPrototypes.check_labels(y_train) raises ValueError
    if labels are missing in LabeledPrototypes."""
    example = LabeledPrototypes(distribution={0: 2, 2: 2}, dim=1)
    y = torch.tensor(data=[0, 0, 1, 1, 2, 2])
    with pytest.raises(ValueError):
        example.check_labels(y_train=y)
