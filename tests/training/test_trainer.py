from random import randint

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from typing_extensions import override

from veq import VQModel
from veq.distances.euclidean import EuclideanDistance
from veq.history import TrainingRun
from veq.losses.base import SupervisedLoss
from veq.losses.glvq import GLVQLoss
from veq.prototypes.labeled_prototypes import LabeledPrototypes
from veq.readouts import WinnerLabel
from veq.training import GradientStrategy
from veq.training.run import Run
from veq.training.strategy import SupervisedGradientStrategy
from veq.training.trainer import Trainer


class MiniStrategy(GradientStrategy[torch.Tensor, SupervisedLoss]):
    """Dummy strategy whose batch is only x."""

    @override
    def step_batch(self, run: Run, batch: torch.Tensor) -> torch.Tensor:
        optimizer = run.optimizer
        assert optimizer is not None
        optimizer.zero_grad()
        y = torch.arange(batch.shape[0]) % 2
        loss = self.loss(run.model(batch), y, run.model.prototypes.labels)
        loss.backward()
        optimizer.step()
        return loss.detach()


def create_model(dim: int = 5, record_history: bool = True) -> VQModel:
    """Create a dummy model for the tests."""
    return VQModel(
        prototypes=LabeledPrototypes(distribution={0: 2, 1: 2}, dim=dim),
        distance=EuclideanDistance(),
        readout=WinnerLabel(),
        record_history=record_history,
    )


def create_strategy() -> SupervisedGradientStrategy:
    return SupervisedGradientStrategy(
        loss=GLVQLoss(), optimizer_cls=torch.optim.SGD, lr=0.1
    )


def test_trainer_fit_supervised():
    """Test no error thrown on training supervised strategy."""
    dim = 5
    model = create_model(dim)
    strategy = create_strategy()
    trainer = Trainer(strategy)
    data = DataLoader(
        dataset=TensorDataset(torch.rand((50, dim)), torch.randint(0, 2, (50,))),
        batch_size=10,
        shuffle=True,
    )
    trainer.fit(model, data, epochs=10)


def test_mini_unsupervised_strategy_fit():
    """Minimal example of a strategy which only takes x as batch."""
    dim = 5
    model = create_model(dim)
    strategy = MiniStrategy(loss=GLVQLoss(), optimizer_cls=torch.optim.SGD, lr=0.1)
    trainer = Trainer(strategy)
    data = torch.rand((50, dim)).split(split_size=5)
    trainer.fit(model, data, epochs=10)


def test_history_record_once_on_fit():
    """Calling `Trainer.fit` records only a single history event."""
    dim = 5
    model = create_model()
    strategy = create_strategy()
    trainer = Trainer(strategy)
    data = DataLoader(
        dataset=TensorDataset(torch.rand((50, dim)), torch.randint(0, 2, (50,))),
        batch_size=10,
        shuffle=True,
    )

    trainer.fit(model, data, epochs=10)
    assert (
        len([1 for event in model.history if isinstance(event.details, TrainingRun)])
        == 1
    )


def test_fit_not_changing_seed():
    """Test seed is not changing throughout training."""
    torch.manual_seed(seed=1337)

    dim = 5
    model = create_model()
    strategy = create_strategy()
    trainer = Trainer(strategy)
    data = DataLoader(
        dataset=TensorDataset(torch.rand((50, dim)), torch.randint(0, 2, (50,))),
        batch_size=10,
        shuffle=True,
    )

    trainer.fit(model, data, epochs=10)

    assert all([event.seed == 1337 for event in model.history])
    assert torch.initial_seed() == 1337


def test_fit_returns_list_of_length_epochs():
    """test fit returns a list of length epochs."""
    epochs = randint(a=1, b=50)
    dim = 5
    model = create_model()
    strategy = create_strategy()
    trainer = Trainer(strategy)
    data = DataLoader(
        dataset=TensorDataset(torch.rand((50, dim)), torch.randint(0, 2, (50,))),
        batch_size=10,
        shuffle=True,
    )

    progress = trainer.fit(model, data, epochs=epochs)
    assert len(progress) == epochs


def test_seed_consistency():
    """test the same random seed produces same outcomes."""
    dim = 5
    data = DataLoader(
        dataset=TensorDataset(torch.rand((50, dim)), torch.randint(0, 2, (50,))),
        batch_size=10,
        shuffle=True,
    )
    strategy = create_strategy()
    trainer = Trainer(strategy)

    # run 1
    torch.manual_seed(seed=1337)
    model = create_model()
    progress_1 = trainer.fit(model, data, epochs=10)

    # run 2
    torch.manual_seed(seed=1337)
    model_2 = create_model()
    progress_2 = trainer.fit(model=model_2, data=data, epochs=10)

    assert progress_1 == progress_2


def test_valid_epoch_values():
    """test epoch must be at least 1."""

    dim = 5
    model = create_model()
    strategy = create_strategy()
    trainer = Trainer(strategy)
    data = DataLoader(
        dataset=TensorDataset(torch.rand((50, dim)), torch.randint(0, 2, (50,))),
        batch_size=10,
        shuffle=True,
    )

    with pytest.raises(ValueError):
        trainer.fit(model, data, epochs=0)
