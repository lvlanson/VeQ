import itertools
from copy import deepcopy

import pytest
import torch
from torch._tensor import Tensor
from torch.utils.data import DataLoader, TensorDataset

from veq.competitions.wta import WinnerTakesAll
from veq.distances.euclidean import SquaredEuclideanDistance
from veq.history import InferenceRuleSet, TrainingRun
from veq.losses import GLVQLoss
from veq.model import VQModel
from veq.prototypes.labeled_prototypes import LabeledPrototypes
from veq.readouts.label import WinnerLabel
from veq.training.run import start_run
from veq.training.strategy import SupervisedGradientStrategy


def create_model(dim: int = 5, record_history: bool = True) -> VQModel:
    """Create a dummy model for the tests."""
    return VQModel(
        prototypes=LabeledPrototypes(distribution={0: 2, 1: 2}, dim=dim),
        distance=SquaredEuclideanDistance(),
        readout=WinnerLabel(),
        record_history=record_history,
    )


def get_data(dim: int = 5) -> tuple[Tensor, Tensor]:
    """Create dummy data."""
    x = torch.rand((5, dim))
    y = torch.tensor([0, 0, 1, 1, 1])
    return x, y


def create_strategy() -> SupervisedGradientStrategy:
    return SupervisedGradientStrategy(
        loss=GLVQLoss(), optimizer_cls=torch.optim.SGD, lr=0.1
    )


def test_start_run_return():
    """Check that start_run returns with correct model and strategy."""
    model = create_model()
    strategy = create_strategy()
    run = start_run(model, strategy, epochs=10)

    assert model == run.model
    assert isinstance(run.optimizer, torch.optim.Optimizer)


def test_prediction():
    """Check that a model still predicts after"""
    x, _ = get_data()

    model = create_model()
    strategy = create_strategy()
    run = start_run(model, strategy, epochs=10)

    assert isinstance(model.predict(x), torch.Tensor)
    assert isinstance(run.model.predict(x), torch.Tensor)


def test_wta_in_glvq_strategy():
    """Check that WTA is set as inference_rule on model for GLVQ Strategy."""

    model = create_model()
    strategy = create_strategy()
    run = start_run(model, strategy, epochs=10)

    assert isinstance(model.inference_rule, WinnerTakesAll)
    assert isinstance(run.model.inference_rule, WinnerTakesAll)


def test_history_record_for_start_run():
    """When start_run is called two history events are expected to be recorded."""

    model = create_model()
    strategy = create_strategy()
    _ = start_run(model, strategy, epochs=10)

    assert isinstance(model.history[-2].details, InferenceRuleSet)
    assert isinstance(model.history[-1].details, TrainingRun)


def test_recorded_run_has_epochs():
    """start_run records epochs correctly."""

    model = create_model()
    strategy = create_strategy()
    _ = start_run(model, strategy, epochs=10)

    assert isinstance(model.history[-1].details, TrainingRun)
    assert model.history[-1].details.epochs == 10


def test_iter_epochs():
    """test if iter_epochs gives `epochs` many iterations, or
    infinitely many for epochs=None."""

    model = create_model()
    strategy = create_strategy()
    run = start_run(model, strategy, epochs=10)

    assert all(
        [
            run_iter == range_iter
            for run_iter, range_iter in zip(run.iter_epochs(), range(10), strict=True)
        ]
    )

    run = start_run(model, strategy)

    assert isinstance(run.iter_epochs(), itertools.count)


def test_seed_consistency():
    """start_run should not change the seed."""
    current_seed = torch.initial_seed()
    model = create_model()
    strategy = create_strategy()
    _ = start_run(model, strategy, epochs=10)
    after_run_seed = torch.initial_seed()
    assert current_seed == after_run_seed


def test_different_optimizers():
    """two start_run calls give two different optimizers."""
    model = create_model()
    strategy = create_strategy()
    optimizer_1 = start_run(model, strategy).optimizer
    optimizer_2 = start_run(model, strategy).optimizer

    assert optimizer_1 != optimizer_2


def test_automatic_inference_rule():
    """if no inference rule is set on model and start_run
    disabled setting the inference rule, the inference rule
    should still be set."""
    model = create_model()
    strategy = create_strategy()
    start_run(model, strategy, overwrite_inference_rule=False)
    assert isinstance(model.inference_rule, WinnerTakesAll)


def test_start_run_overwrites_inference_rule():
    """start_run sets the inference rule from the strategy
    even if an inference_rule is already set."""
    model = create_model()
    inference_rule_before = WinnerTakesAll()
    model.set_inference_rule(inference_rule_before)
    strategy = create_strategy()
    start_run(model, strategy)
    assert model.inference_rule is not inference_rule_before


def test_no_overwrite_of_inference_rule():
    """start_run does not overwrite or set the inferencerule."""
    model = create_model()
    inference_rule_before = WinnerTakesAll()
    model.set_inference_rule(inference_rule_before)
    strategy = create_strategy()
    start_run(model, strategy, overwrite_inference_rule=False)
    assert model.inference_rule is inference_rule_before


def test_step_batch():
    """test that step_batch and step return the same loss."""
    model = create_model()
    model_2 = deepcopy(x=model)
    strategy = create_strategy()
    run = start_run(model, strategy)
    run_2 = start_run(model_2, strategy)
    x, y = get_data()
    loss_batch_step = strategy.step_batch(run, batch=(x, y))

    loss_single_step = strategy.step(run_2, x, y)
    assert loss_batch_step == loss_single_step


def test_step_batch_with_dataloader():
    """test if code runs on dataloader batches."""
    # data
    dim = 5
    x_train = torch.rand((50, dim))
    y_train = torch.randint(0, 2, (50,))
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=10, shuffle=True)

    # model, strategy, run
    model = create_model(dim)
    strategy = create_strategy()
    run = start_run(model, strategy)
    loss = -1
    for batch in loader:
        loss = strategy.step_batch(run, batch)

    assert isinstance(loss, torch.Tensor)


@pytest.mark.parametrize(
    argnames="batch",
    argvalues=[
        torch.rand(2, 3),  # tensor with 2 rows: would be split silently
        [torch.rand(10, 3)],  # list without labels
    ],
)
def test_step_batch_rejects_missing_labels(batch) -> None:
    model = create_model()
    strategy = create_strategy()
    run = start_run(model, strategy)
    with pytest.raises(TypeError):
        strategy.step_batch(run, batch)


def test_type_error_single_tensor():
    """test that a single tensor causes typeerror."""
