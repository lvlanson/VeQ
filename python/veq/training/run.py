"""Run is a data container for strategy arguments."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass
from itertools import count
from typing import TYPE_CHECKING

import torch
from torch import nn

from veq.history import EventSource, TrainingRun
from veq.model import VQModel

if TYPE_CHECKING:
    from veq.training.strategy import Strategy


@dataclass(frozen=True)
class Run(nn.Module):
    """Training run data container.

    Attributes:
        model: the vector quantization model as `VQModel`
        optimizer: optimizer method tailored to model as
                   `torch.optim.Optimizer`, or `None` if
                   heuristic model
        epochs: the epochs which will be used for training
                as `int` or `None` for training on stopping
                criterion
    """

    model: VQModel
    optimizer: torch.optim.Optimizer | None
    epochs: int | None = None

    def iter_epochs(self) -> Iterator[int]:
        """Yield the epoch numbers, without end if `epochs` is None."""
        if self.epochs is None:
            return count()
        return iter(range(self.epochs))


def start_run(
    model: VQModel,
    strategy: Strategy,
    epochs: int | None = None,
    overwrite_inference_rule: bool = True,
) -> Run:
    """Builds the run object for training.

    Training only needs `strategy.step(run, x, y)`, where run contains the model
    and the optimizer. The optimizer is specifically tuned to train the model's
    parameter.

    This method takes care that everything is packaged and configured correctly:
        - model is setup with inference rule from the strategy
        - model records training details
        - optimizer setup in strategy built with model

    Args:
        model: the vector quantizer which is to be trained as `VQModel`

        strategy: the training strategy as `Strategy`

        epochs: number of epochs the model is going to be trained on as `int`

        overwrite_inference_rule: overwrites the inference_rule set by the user, if
                            one is set, otherwise will set automatically

    Returns: `Run` object holding the model and optimizer
    """
    inference_rule = deepcopy(x=strategy.inference_rule())
    if model.inference_rule is None or overwrite_inference_rule:
        model._set_inference_rule(rule=inference_rule, source=EventSource.TRAINING)
    details = TrainingRun(strategy=strategy.config(), epochs=epochs)
    model._record_training_run(details)
    optimizer = strategy.build_optimizer(model)
    return Run(model=model, optimizer=optimizer, epochs=epochs)
