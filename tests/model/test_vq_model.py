"""Unittest for VQModel."""

import random

import pytest
import torch
from torch._tensor import Tensor
from typing_extensions import override

from veq import VQModel
from veq.competitions.wta import WinnerTakesAll
from veq.component import ComponentConfig
from veq.distances.base import Distance
from veq.distances.euclidean import EuclideanDistance, SquaredEuclideanDistance
from veq.history import (
    ComponentSet,
    ConfigChanged,
    EventSource,
    InferenceRuleSet,
    Slot,
    TrainingRun,
)
from veq.prototypes.labeled_prototypes import LabeledPrototypes
from veq.readouts.label import WinnerLabel


def create_model(dim: int = 5, record_history: bool = True) -> VQModel:
    """Create a dummy model for the tests."""
    return VQModel(
        prototypes=LabeledPrototypes(distribution={1: 2, 2: 2}, dim=dim),
        distance=EuclideanDistance(),
        readout=WinnerLabel(),
        record_history=record_history,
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
    batch_size = random.randint(a=1, b=1000)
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
    model.set_inference_rule(rule=WinnerTakesAll())
    batch_size = random.randint(a=1, b=1000)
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
    """Test if changing to another component records historyevent."""
    model = create_model()
    model.distance = SquaredEuclideanDistance()

    assert isinstance(model.history[-1].details, ComponentSet)


def test_history_inference_rule():
    """Test when setting inference rule, that history record is produced."""
    model = create_model()
    model.set_inference_rule(rule=WinnerTakesAll())

    assert isinstance(model.history[-1].details, InferenceRuleSet)


def test_no_history_recording():
    """Test that no history is recorded, when"""
    model = create_model(record_history=False)

    assert len(model.history) == 0


def test_training_run_recording():
    """Test history recording for training runs."""

    model = create_model()
    training_run = TrainingRun(
        strategy=ComponentConfig(cls=WinnerLabel, settings=WinnerLabel().settings()),
        epochs=1,
    )
    model._record_training_run(details=training_run)

    assert model.history[-1].source == EventSource.TRAINING
    assert model.history[-1].details == training_run


def test_init_history():
    """Test all three components are recorded when initialized."""
    model = create_model()

    sources = [
        event.details.slot
        for event in model.history
        if isinstance(event.details, ComponentSet)
    ]
    assert Slot.PROTOTYPES in sources
    assert Slot.DISTANCE in sources
    assert Slot.READOUT in sources


def test_seed_consistency():
    """Every event recorded should have the same seed on creating a VQModel."""
    seed = torch.initial_seed()
    model = create_model()

    for event in model.history:
        assert event.seed == seed


class DummyDistance(Distance):
    some_setting = 0

    def __init__(self, some_setting: int = 0):
        super().__init__()
        self.some_setting = some_setting

    @override
    def forward(self, x: torch.Tensor, w: torch.Tensor) -> Tensor:
        return torch.tensor(data=[0])

    @override
    def settings(self) -> dict[str, object]:
        return {"some_setting": self.some_setting}


def test_set_attr_correct_old_new():
    """Setting and attribute in a VQModel should store old and new settings
    correctly."""
    model = VQModel(
        prototypes=LabeledPrototypes(distribution={0: 1, 1: 1}, dim=1),
        distance=DummyDistance(),
        readout=WinnerLabel(),
    )
    model.distance = model.distance.replace(some_setting=1)

    assert isinstance(model.history[-1].details, ConfigChanged)
    assert model.history[-1].details.changes["some_setting"] == 1


def test_prototype_setting():
    """testing that changing prototypes in settings, does not change prototypes
    positions themselves."""

    prototypes = LabeledPrototypes(distribution={0: 1, 1: 1}, dim=5)
    settings = prototypes.settings()

    assert isinstance(settings["distribution"], dict)
    settings["distribution"][0] = 2

    assert prototypes._distribution[0] == 1


def test_prototype_history():
    """testing that changing prototypes distribution does not record dim in history."""
    model = create_model()
    model.prototypes = model.prototypes.replace(distribution={0: 3, 1: 1})
    changes = []
    for event in model.history:
        if isinstance(event.details, ConfigChanged):
            changes.extend(event.details.changes.keys())
    assert "dim" not in changes
