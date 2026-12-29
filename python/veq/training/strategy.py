"""Learning Strategies.

The strategy directs the learning procedure. It will hold at least
the inference rule, which determines how to measure the classification
performance of a model. It also directs how a model is being optimized.
There will be strategies which will use gradients (unsupervised and
supervised), but there are also models which optimize themselves by
heuristic methods.
"""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

import torch
from torch.optim import Optimizer
from typing_extensions import override

from veq.competitions.base import UnsupervisedCompetition
from veq.component import ComponentConfig
from veq.losses.base import Loss, SupervisedLoss
from veq.model import VQModel
from veq.training.run import Run

# custom type for either torch.tensor or
# tuple[torch.Tensor, torch.Tensor]
BatchT = TypeVar(name="BatchT")
LossT = TypeVar(name="LossT", bound=Loss)


# make generic type BatchT available to class
class Strategy(ABC, Generic[BatchT]):
    """Strategy abstract base class.

    The strategy directs the learning procedure. It will hold at least
    the inference rule, which determines how to measure the classification
    performance of a model. It also directs how a model is being optimized.
    There will be strategies which will use gradients (unsupervised and
    supervised), but there are also models which optimize themselves by
    heuristic methods.
    """

    @abstractmethod
    def inference_rule(self) -> UnsupervisedCompetition:
        """Getter method for the inference rule of the strategy.

        Returns: the inference rule of the strategy (likely the model)
        """

    @abstractmethod
    def config(self) -> ComponentConfig:
        """Returns the configuration of the strategy.

        Returns: configuration of the strategy as `ComponentConfig`
        """

    @abstractmethod
    def step_batch(self, run: Run, batch: BatchT) -> torch.Tensor:
        """Wrapper for the step function called by `Trainer`.

        Trainer will call fit on any `Strategy`, hence it must be
        able to deal with Supervised and Unsupervised Strategies.
        `step_batch` generalizes the call using the abstract type
        `BatchT` to include only data points, or tuples of data points
        and labels.

        Args:
            run: dataclass containing the model and optimizer as `Run`
            batch: generic type for whatever the native stepfunction requires
                   as `Generic[BatchT]`

        Returns: Result of the forward pass of the strategy (step) as `torch.Tensor`
        """

    def build_optimizer(self, model: VQModel) -> torch.optim.Optimizer | None:
        """If a strategy can build an optimizer this function will be overridden."""
        return None


class GradientStrategy(Strategy[BatchT], ABC, Generic[BatchT, LossT]):
    """Strategy abstract base class using gradients."""

    _loss: LossT
    _optimizer_cls: type[Optimizer]

    def __init__(
        self, loss: LossT, optimizer_cls: type[Optimizer], **optimizer_settings
    ):
        """Constructor for any `GradientStrategy`.

        Any `GradientStrategy` requires
            - a loss function
            - an optimizer passed as a class
            - settings to initialize the optimizer
        The strategy exists independet of a model, so strategy can be used on any
        Vector Quantization model. `GradientStrategy.build_optimizer` will build
        the optimizer by passing the model to it.

        Args:
            loss: loss of the model as some `Loss`
            optimizer_cls: the optimization method as `torch.optim.Optimizer`
            optimizer_settings: initializer for `optimizer_cls` as **kwargs
        """
        self._loss = loss
        self._optimizer_cls = optimizer_cls
        self._optimizer_settings = optimizer_settings

    def build_optimizer(self, model: VQModel) -> Optimizer | None:
        """Builds the optimizer of for the gradientstrategy.

        Args:
            model: the model the strategy is being built for as `VQModel`

        Returns: an optimizer for learning as `torch.optim.Optimizer`.
        """
        return self._optimizer_cls(model.parameters(), **self._optimizer_settings)

    def config(self) -> ComponentConfig:
        """Returns the configuration of GradientStrategy.

        Returns: configuration of `GradientStrategy` as `ComponentConfig`
        """
        return ComponentConfig(
            cls=type(self),
            settings={
                "loss": self._loss,
                "optimizercls": self._optimizer_cls,
                "optimizer_settings": dict(self._optimizer_settings),
            },
        )

    @property
    def loss(self) -> LossT:
        """Returns the current loss of the strategy.

        Returns: loss of the strategy as `Loss`
        """
        return self._loss

    @override
    def inference_rule(self) -> UnsupervisedCompetition:
        """Returns the inference rule.

        Returns: inference rule linked to the `Loss` as `UnsupervisedCompetition`
        """
        return self.loss.inference_rule()


class SupervisedGradientStrategy(
    GradientStrategy[tuple[torch.Tensor, torch.Tensor], SupervisedLoss]
):
    """Learning Strategy for Supervised Gradient Learning."""

    def __init__(
        self, loss: SupervisedLoss, optimizer_cls: type[Optimizer], **optimizer_settings
    ):
        if not isinstance(loss, SupervisedLoss):
            raise TypeError(f"""argument loss is supposed to be `SupervisedLoss`,
                                 instead received {type(loss)}""")
        if not (
            isinstance(optimizer_cls, type)
            and issubclass(optimizer_cls, torch.optim.Optimizer)
        ):
            raise TypeError(f"""argument optimizer_cls is not of type `Optimizer`,
                                got {type(optimizer_cls)} instead.""")
        super().__init__(loss, optimizer_cls, **optimizer_settings)

    def step(self, run: Run, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Single training step.

        The step does not check whether every label in `y` has a prototype. If one
        is missing, the loss can become `nan`. If you write your own training loop,
        call `model.prototypes.check_labels(y_train)` once before it.

        Args:
            run: dataobject containing the model and the optimizer as `Run`
            x: batch of data points for optimization step as `torch.Tensor`
               with (n_batch, dim)
            y: labels of the data points as `torch.Tensor` (n_batch,)

        Returns: loss value as `torch.Tensor`
        """
        model, optimizer = run.model, run.optimizer
        if optimizer is None:
            raise ValueError(
                "optimizer is `None` but expected `torch.optim.Optimizer` instead."
            )
        optimizer.zero_grad()  # forget old gradients
        distances = model(x)  # (batch, n_prototypes)
        loss = self.loss(distances, y, model.prototypes.labels)
        loss.backward()  # compute gradients
        optimizer.step()  # move prototypes

        return loss.detach()

    @override
    def step_batch(
        self, run: Run, batch: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        """Wrapper for Trainer to resolve generic Strategy.

        The `Trainer` will call the `Strategy.step_batch` function
        since supervised and unsupervised strategies have different
        signatures on the step function. `step_batch` will simply call
        the `step` function with the expected signature input.

        Args:
            run: dataclass containing the model and the optimizer as `Run`
            batch: tuple (x: data points, y: labels) as `tuple[torch.Tensor,
            torch.Tensor]`

        Returns: forward pass of the strategy as `torch.Tensor`
        """
        if len(batch) != 2:
            raise TypeError(
                f"""batch should contain two tensors, but {len(batch)} was given."""
            )
        if batch[0].dim() != 2:
            raise TypeError(
                f"""x is supposed to be of dimension 2, but {batch[0].dim()}
                was given."""
            )
        if batch[0].shape[0] != batch[1].shape[0]:
            raise TypeError(
                f"""x and y are supposed to have same count, but x has
                {batch[0].shape[0]} and y has {batch[1].shape[0]}."""
            )
        x, y = batch
        return self.step(run, x, y)
