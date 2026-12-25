"""Unittest for VQModel."""

import random

import pytest
import torch

from veq import VQModel
from veq.competitions.wta import WinnerTakesAll
from veq.distances.euclidean import EuclideanDistance, SquaredEuclideanDistance
from veq.history import ComponentSet, ConfigChanged
from veq.prototypes.labeled_prototypes import LabeledPrototypes
from veq.readouts.label import WinnerLabel


def create_model(dim: int = 5) -> VQModel:
    """Create a dummy model for the tests."""
    return VQModel(
        prototypes=LabeledPrototypes(distribution={1: 2, 2: 2}, dim=dim),
        distance=EuclideanDistance(),
        readout=WinnerLabel(),
    )


def test_forward_shape():
    """Testing if batch-size input matches batch-size output.

    The model takes a data point, and returns the distances over all prototypes.
    For many data points we get respectively for all data points (batch_size)
    and all prototypes (n_prototypes) the respective tensor. We check if the
    batch_size is correct by randomized batch_sizes.
    """
    dim = 5
    model = create_model(dim)
    batch_size = random.randint(1, 1000)
    x = torch.rand((batch_size, dim))

    distances = model(x)

    assert distances.shape[0] == batch_size


def test_inference_rule_not_set():
    """Test if non-set inference rule raises `RuntimeError`."""

    dim = 5
    batch_size = 1
    model = create_model(dim)
    x = torch.rand((batch_size, dim))

    with pytest.raises(RuntimeError):
        model.predict(x)


def test_inference_batch_size():
    """Test if the prediction of WTA is of correc batch size."""
    dim = 5
    model = create_model(dim)
    model.set_inference_rule(WinnerTakesAll())
    batch_size = random.randint(1, 1000)
    x = torch.rand((batch_size, dim))

    prediction = model.predict(x)

    assert prediction.shape[0] == batch_size


def test_history_at_init():
    """Test if a fresh model as three HistoryEvents."""
    model = create_model()
    assert len(model.history) == 3


def test_history_config_changed():
    """Test if changing EuclideanDistance settings records historyevent."""
    model = create_model()
    model.distance = model.distance.replace()

    assert isinstance(model.history[-1].details, ConfigChanged)
    assert len(model.history[-1].details.changes.items()) == 0

    # this is an issue, because replacing with different dim would cause
    # an issue
    # model.prototypes = model.prototypes.replace()
    # need more tests for changes on components


def test_history_component_set():
    """Test if changing to another component records historyevent"""
    model = create_model()
    model.distance = SquaredEuclideanDistance()

    assert isinstance(model.history[-1].details, ComponentSet)
