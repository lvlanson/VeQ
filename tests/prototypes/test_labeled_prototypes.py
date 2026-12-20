"""Unittest for veq.protypes.labeled_prototypes"""

import torch
from torch import nn

from veq.prototypes.labeled_prototypes import LabeledPrototypes


def test_has_right_config():

    example = LabeledPrototypes({0: 2, 1: 1}, dim=3)
    config = example.config()

    assert config.cls == LabeledPrototypes
    assert config.settings == {
        "distribution": {0: 2, 1: 1},
        "dim": 3,
    }
