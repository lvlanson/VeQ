from copy import deepcopy

import pytest
import torch

from veq import SupervisedGradientStrategy
from veq.competitions.closest import ClosestCorrectAndWrong
from veq.competitions.wta import WinnerTakesAll
from veq.distances.euclidean import SquaredEuclideanDistance
from veq.losses.glvq import GLVQLoss
from veq.model import VQModel
from veq.prototypes.labeled_prototypes import LabeledPrototypes
from veq.readouts.label import WinnerLabel
from veq.training.run import Run


def create_model(dim: int = 5, record_history: bool = True) -> VQModel:
    """Create a dummy model for the tests."""
    return VQModel(
        prototypes=LabeledPrototypes(distribution={0: 2, 1: 2}, dim=dim),
        distance=SquaredEuclideanDistance(),
        readout=WinnerLabel(),
        record_history=record_history,
    )


def test_glvq_step():
    """Test if a step function changes prototypes."""
    model = create_model(dim=5)
    prototypes_before = deepcopy(model.prototypes)
    loss = GLVQLoss(competition=ClosestCorrectAndWrong())
    strategy = SupervisedGradientStrategy(
        loss=loss, optimizer_cls=torch.optim.SGD, lr=0.1
    )
    run = Run(model=model, optimizer=strategy.build_optimizer(model=model))

    x = torch.rand(size=(5, 5))
    y = torch.tensor(data=[0, 0, 1, 1, 0])
    strategy.step(run, x, y)

    assert not torch.all(model.prototypes() == prototypes_before())


def test_loss_minimization():
    """Test loss is minimized using SGD."""
    x = torch.tensor(data=[[0.0, 0.0], [0.0, 1.0], [4.0, 4.0], [4.0, 5.0]])
    y = torch.tensor(data=[0, 0, 1, 1])

    prototypes = LabeledPrototypes(distribution={0: 1, 1: 1}, dim=2)
    with torch.no_grad():
        prototypes.positions.copy_(other=torch.tensor(data=[[1.0, 2.0], [3.0, 3.0]]))

    model = VQModel(
        prototypes=prototypes,
        distance=SquaredEuclideanDistance(),
        readout=WinnerLabel(),
    )
    strategy = SupervisedGradientStrategy(
        loss=GLVQLoss(), optimizer_cls=torch.optim.SGD, lr=0.1
    )
    run = Run(model, optimizer=strategy.build_optimizer(model))

    losses = [strategy.step(run, x, y).item() for _ in range(20)]

    assert losses[-1] < losses[0]


def test_wta_in_supervised_gradient_strategy():
    """Test WTA is inference_rul using GLVQLoss."""
    assert isinstance(
        SupervisedGradientStrategy(
            loss=GLVQLoss(), optimizer_cls=torch.optim.SGD, lr=0.1
        ).inference_rule(),
        WinnerTakesAll,
    )


def test_config_cls():
    """Test config cls of SupervisedGradientStrategy matches."""
    strategy = SupervisedGradientStrategy(
        loss=GLVQLoss(), optimizer_cls=torch.optim.SGD, lr=0.1
    )
    assert strategy.config().cls == SupervisedGradientStrategy


def test_optimizer_build():
    """Test that the optimizer is built correctly from the build_optimizer"""
    model = create_model()
    strategy = SupervisedGradientStrategy(
        loss=GLVQLoss(), optimizer_cls=torch.optim.SGD, lr=0.1
    )
    optimizer = strategy.build_optimizer(model)

    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.param_groups[0]["lr"] == 0.1


def test_one_strategy_two_models():
    """Test that optimizing one model with the same strategy does not change
    the other."""
    model_1 = create_model(dim=5)
    model_2 = create_model(dim=5)

    strategy = SupervisedGradientStrategy(
        loss=GLVQLoss(), optimizer_cls=torch.optim.SGD, lr=0.1
    )
    optimizer_1 = strategy.build_optimizer(model=model_1)
    optimizer_2 = strategy.build_optimizer(model=model_2)

    run_1 = Run(model=model_1, optimizer=optimizer_1)
    run_2 = Run(model=model_2, optimizer=optimizer_2)

    _model_1 = deepcopy(model_1)
    for _ in range(20):
        strategy.step(run=run_2, x=torch.rand((5, 5)), y=torch.zeros(5))

    assert torch.all(run_1.model.prototypes() == _model_1.prototypes())
    assert torch.all(model_1.prototypes() == _model_1.prototypes())


def test_step_without_optimizer():
    """Test optimizer_none raises TypeError on SupervisedGradientStrategy."""
    with pytest.raises(TypeError):
        SupervisedGradientStrategy(loss=GLVQLoss(), optimizer_cls=None)  # pyright: ignore[reportArgumentType]
