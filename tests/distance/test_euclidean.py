import torch

from veq import SupervisedGradientStrategy, VQModel, start_run
from veq.distances.euclidean import EuclideanDistance
from veq.losses import GLVQLoss
from veq.prototypes.labeled_prototypes import LabeledPrototypes
from veq.readouts import WinnerLabel


def test_zero_distance_gradient():
    """If prototype and data point have zero distance, the euclidean distance
        takes the square root of infinity. In the backward pass this gives infinity
        derivative.


    The distance is d = sqrt(s) with s = ||x - w||^2. By the chain rule, its
    gradient with respect to a prototype w is

        dd/dw = 1 / (2 * sqrt(s)) * 2 * (w - x)

    For x = w we have s = 0. The first factor becomes 1 / 0 = inf and the second
    factor becomes 0. Their product inf * 0 is undefined, hence `nan`.
    """

    x = torch.tensor([[1.0, 2.0]])
    w = torch.tensor([[1.0, 2.0], [4.0, 6.0]], requires_grad=True)
    EuclideanDistance()(x, w).sum().backward()
    assert torch.all(w.grad == torch.tensor(data=[[0.0, 0.0], [0.6, 0.8]]))


def test_zero_distance():
    """If prototype and data point match, eucliden distance should return 0."""

    x = torch.tensor([1.0, 1.0]).unsqueeze(0)

    distance = EuclideanDistance()(x, x)

    assert distance[0] == 0


def test_grad_correctness():
    """Test if gradient is computed correctly by comparing two analytical and numerical
    gradients."""
    x = torch.rand(4, 3, dtype=torch.float64, requires_grad=True)
    w = x[:2].detach().clone().requires_grad_()  # prototypes lie on data points
    assert torch.autograd.gradcheck(EuclideanDistance(), (x, w))


def test_glvq_loss():
    """Test if data points match prototypes, that prototypes stay finite."""

    x = torch.rand((5, 5), dtype=torch.float64)
    w = torch.nn.Parameter(data=x[:2], requires_grad=True)
    y = torch.tensor([0, 1, 0, 0, 1])
    prototypes = LabeledPrototypes(distribution={0: 1, 1: 1}, dim=5)
    prototypes.positions = w
    model = VQModel(prototypes, distance=EuclideanDistance(), readout=WinnerLabel())
    strategy = SupervisedGradientStrategy(
        loss=GLVQLoss(), optimizer_cls=torch.optim.SGD, lr=0.1
    )
    run = start_run(model, strategy, epochs=1)
    strategy.step(run, x, y)
    assert not torch.all(
        torch.isinf(input=torch.tensor(data=model.prototypes.positions))
    )
