import torch
from torch.utils.data import DataLoader, TensorDataset

from veq import SupervisedGradientStrategy, Trainer, start_run
from veq.distances.euclidean import SquaredEuclideanDistance
from veq.losses import GLVQLoss
from veq.model import VQModel
from veq.prototypes.labeled_prototypes import LabeledPrototypes
from veq.readouts import WinnerLabel


def generate_data(batch_size: int = 32) -> DataLoader:
    torch.manual_seed(seed=0)
    x0 = torch.randn(100, 2) + torch.tensor(data=[-2.0, 0.0])  # class 0
    x1 = torch.randn(100, 2) + torch.tensor(data=[+2.0, 0.0])  # class 1
    x = torch.cat(tensors=[x0, x1])
    y = torch.cat(tensors=[torch.zeros(100), torch.ones(100)]).long()
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)


def glvq_model() -> VQModel:
    return VQModel(
        prototypes=LabeledPrototypes(distribution={0: 1, 1: 1}, dim=2),
        distance=SquaredEuclideanDistance(),
        readout=WinnerLabel(),
    )


def glvq_strategy() -> SupervisedGradientStrategy:
    return SupervisedGradientStrategy(
        loss=GLVQLoss(), optimizer_cls=torch.optim.SGD, lr=0.1
    )


def test_learning_capability():
    """Testing that learning for easy dataset reaches at least 0.95 accuracy."""
    data = generate_data()
    model = glvq_model()
    strategy = glvq_strategy()
    trainer = Trainer(strategy)
    trainer.fit(model, data, epochs=30)

    assert isinstance(data.dataset, TensorDataset)
    x, y = data.dataset.tensors
    predictions = model.predict(x)
    accuracy = (predictions == y).float().mean()

    assert accuracy >= 0.95


def test_loss_minimization():
    """Test loss is decreasing from the first to the last epoch."""
    data = generate_data()
    model = glvq_model()
    strategy = glvq_strategy()
    trainer = Trainer(strategy)
    losses = trainer.fit(model, data, epochs=30)

    assert losses[0] > losses[-1]


def test_constintency_in_approaches():
    """There are two ways how to use the framework, all should yield
    the same results."""

    ### Note for consistency everything which depends on randomness
    ### needs to be initialized again, such that random processes
    ### give the same result, generate_data sets seed

    # Trainer Approach
    data = generate_data()
    model = glvq_model()
    strategy = glvq_strategy()
    trainer = Trainer(strategy)
    losses_1 = trainer.fit(model, data, epochs=30)

    # start_run approach
    data = generate_data()
    model = glvq_model()
    strategy = glvq_strategy()
    run = start_run(model, strategy, epochs=30)

    losses_2 = []
    for _ in run.iter_epochs():
        temp_loss = []
        for x, y in data:
            temp_loss.append(strategy.step(run, x, y))
        losses_2.append(torch.Tensor(temp_loss).mean())

    assert losses_1 == losses_2
