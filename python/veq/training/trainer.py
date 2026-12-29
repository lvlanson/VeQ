"""Trainer object for simplifying training procedure."""

from collections.abc import Iterable
from typing import Generic

import torch

from veq import VQModel
from veq.training.run import start_run
from veq.training.strategy import BatchT, Strategy


class Trainer(Generic[BatchT]):
    """Trainer class for simple fitting of models.

    For the easiest level of usage the trainer object allows to simply call a fit
    method to train a model fully. **At this stage epoch is required, at some point
    stopping criterions can be added.**

    Since the strategy can either be supervised or unsupervised, passing data to
    step_batch is generic, thus trainer is generic on that argument, i.e. `BatchT`.
    If the model is supervised `BatchT` turns into `tuple[torch.Tensor, torch.Tensor]`,
    where its a tuple of data and labels. If it is unsupervised it turns into
    `torch.Tensor`.

    Attributes:
        strategy: the learning strategy for the model as subclass of `Strategy`.
    """

    strategy: Strategy

    def __init__(self, strategy: Strategy[BatchT]) -> None:
        """Constructor for the Trainer object.

        Args: strategy is the learning strategy for the model as `Strategy`.
        """
        self.strategy = strategy

    def fit(self, model: VQModel, data: Iterable[BatchT], epochs: int) -> list[float]:
        """Trains the model fully.

        The fit function is the shorthand for training a model completely. **At this
        stage only training for a number of epochs is supported, at later stage stopping
        criterion will be added.**

        Args:
            model: the model which is to be trained as `VQModel`
            data: data of the generic form `BatchT` as `Iterable`
            epochs: number of iterations the model is trained on
        """
        if epochs < 1:
            raise ValueError(f"epochs must be at least 1, but got {epochs} instead")
        run = start_run(model, self.strategy, epochs=epochs)
        progress = []
        for _ in run.iter_epochs():
            progress_list = []
            for batch in data:
                progress_list.append(self.strategy.step_batch(run, batch))
            progress.append(torch.tensor(data=progress_list).mean())

        return progress
