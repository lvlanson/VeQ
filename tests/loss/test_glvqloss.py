"""Unittests for GLVQLoss."""

import torch

from veq.competitions.wta import WinnerTakesAll
from veq.losses.glvq import GLVQLoss


def test_mean_loss_computation() -> None:
    """Testing mean loss computation over a batch size 2.

    Expected situation is to have
        ```
            d_plus = [1.0, 3.0]
            d_minus = [3.0, 1.0]
        ```
    thus mu = [0.5, -0.5] which averages to 0.
    """
    distances = torch.tensor([[1.0, 3.0], [1.0, 3.0]])
    y = torch.tensor([0, 1])
    prototype_labels = torch.tensor([0, 1])
    loss = GLVQLoss()(distances, y, prototype_labels)

    assert loss == 0.0


def test_mu_range() -> None:
    """Testing that mu is always bounded by [-1,1].

    No matter the input to the loss, mu never averages outside
    [-1,1]. Specifically, the test stresses the output on batch
    size of 1, i.e. specifically testing mu itself. 5 tests will
    run at random each time this test will be invoked.
    """
    for _ in range(5):
        distances = torch.rand(10)
        y = torch.tensor([0])
        prototype_labels = torch.cat([torch.zeros(5), torch.ones(5)])
        loss = GLVQLoss()(distances, y, prototype_labels)
        assert loss >= -1 and loss <= 1


def test_auto_grad() -> None:
    """Testing that GLVQLoss is sensibly differentiable by autograd.

    Testing on fixed inputs, such that the result is a clear differential without
    any kinks, where we would have a tie between prototypes.
    """
    distances = torch.tensor(
        [[0.5, 2.0, 1.2], [1.8, 0.3, 0.9]],
        dtype=torch.float64,
        requires_grad=True,
    )  # (b, k) = (2, 3)
    y = torch.tensor([0, 1])  # (b,)
    prototype_labels = torch.tensor([0, 1, 2])  # (k,)
    assert torch.autograd.gradcheck(
        lambda d: GLVQLoss()(d, y, prototype_labels), (distances,)
    )


def test_glvqloss_inference_rule() -> None:
    """Testing GLVQLoss standard returns WTA as inference rule."""

    assert isinstance(GLVQLoss().inference_rule(), WinnerTakesAll)
