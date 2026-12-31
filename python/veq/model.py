"""Vector Quantization Model Template Class."""

import torch
from torch import nn
from typing_extensions import override

from veq.competitions.base import UnsupervisedCompetition
from veq.component import Component, ComponentConfig
from veq.distances.base import Distance
from veq.history import (
    ComponentSet,
    ConfigChanged,
    EventSource,
    History,
    InferenceRuleSet,
    Slot,
    TrainingRun,
)
from veq.prototypes.base import Prototypes
from veq.readouts.base import ReadOut


class VQModel(nn.Module):
    """General Class of a Vector Quantization Model.

    A Vector Quantization Model `VQModel` follows the principles
    of vector quantization. The model's weights are prototypes,
    which are vectors. Those are moved in some space (sometimes
    where the data lives, sometimes in a different space mapped
    from/to the data) to optimize some learning objective, which
    results in a model.

    Attributes:
        distance: distance function used to compute the distance
                  of data point(s) and prototypes of type
                  `Distance`

        readout: function which converts a `CompetitionResult` into
                 a prediction of classes/labels of type `ReadOut`

        prototypes: the model's parameter which are sought to be
                    optimized of type `Prototypes`

        inference_rule: the model's inference rule as
                        `UnsupervisedCompetition`

        history: the model's history how it was setup, how it was
                 used, how it was changed over time of type `History`
    """

    distance: Distance
    readout: ReadOut
    prototypes: Prototypes
    _inference_rule: UnsupervisedCompetition | None
    _history: History

    def __init__(
        self,
        prototypes: Prototypes,
        distance: Distance,
        readout: ReadOut,
        *,
        record_history: bool = True,
    ) -> None:
        """Constructor of `VQModel`.

        Args:
            prototypes: the model's parameters of type `Prototypes`
            distance: distance function for d(X,W) of type `Distance`
            readout: converts `CompetitionResult` to a prediction of type `ReadOut`
            record_history: flag if changes on the model will be recorded as `bool`
        """
        super().__init__()
        self._history = History(enabled=record_history)
        self.distance = distance
        self.prototypes = prototypes
        self.readout = readout

        self._inference_rule = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model computing the distance d(X,W).

        Args:
            x: data point(s) as `torch.Tensor` (n_batch, dim)
        """
        return self.distance(x, self.prototypes())

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Prediction for current state of the model.

        Uses the currently set inference rule using the distance of the model
        to create a `CompetitionResult`. This is then processed by the `self.readout`
        to output the predictions as classes. Note, a `inference_rule` must be set
        by `self.set_inference_rule(rule: UnsupervisedCompetition)`.

        Args:
            x: data point(s) as `torch.Tensor` (n_batch, dim)
        """
        if not self._inference_rule:
            raise RuntimeError(
                """Call `start_run()` or
                `VQModel.set_inference_rule(rule: UnsupervisedCompetition)`"""
            )
        with torch.no_grad():
            result = self._inference_rule(self.distance(x, self.prototypes()))
            return self.readout(result, self.prototypes.labels)

    def _set_inference_rule(
        self, rule: UnsupervisedCompetition, source: EventSource
    ) -> None:
        """Private method for setting the inference rule.

        Private stage is necessary for recording a `HistoryEvent` with
        correct flag passed by source.

        Args:
            rule: the competition rule for inference as `UnsupervisedCompetition`
            source: source of the event recording (USER/TRAINING) as `EventSource`
        """
        details = InferenceRuleSet(
            rule=ComponentConfig(cls=type(rule), settings=rule.settings())
        )
        self._history.record(source, details)
        self._inference_rule = rule

    def set_inference_rule(self, rule: UnsupervisedCompetition) -> None:
        """Setting inference rule wrapper.

        Since this will always be user invoked, a wrapper for passing
        `EventSource.USER` as source to the `self._inference_rule`
        setter.

        Args:
            rule: the competition rule for inference as `UnsupervisedCompetition`
        """
        self._set_inference_rule(rule, source=EventSource.USER)

    @property
    def inference_rule(self) -> UnsupervisedCompetition | None:
        """Getter for the inference rule.

        Returns: Inference rule the model uses as `UnsupervisedCompetition`.
        """
        return self._inference_rule

    @property
    def history(self) -> History:
        """Getter for the history of the model.

        Returns: Recorded history of the model as `History`.
        """
        return self._history

    def _record_training_run(self, details: TrainingRun) -> None:
        """Private method for recording a training run.

        Called by the wrapper to ensure correct flag is set
        `EventSource.Training`.

        Args:
            details: details of the training for reproduction as
                     `TrainingRun`
        """
        self.history.record(EventSource.TRAINING, details)

    @override
    def __setattr__(self, name: str, value: torch.Tensor | nn.Module) -> None:
        """Custom attribute setter for recording history.

        Everytime an attribute is set or changed, a `HistoryEvent` will be recorded.
        The function first checks to get hold of the old settings if they exist. If
        then one of the designated slots is going to be changed, a distinction is being
        made.

        First, if a component's settings is changed, then a `ConfigChanged` event
        is recorded. Therefore, only the changed values will be recorded.

        Second, if a component is fully replaced by a completely different component,
        this will be recorded as a `ComponentSet` event.

        Args:
            name: name of the attribute which is changed
            value: value of what the attribute is changed to
        """
        # check if component is initialized
        try:
            old = self.__getattr__(name)
        except Exception:
            old = None
        super().__setattr__(name, value)

        print(old, value)
        # recordable attributes
        slots = [slot.name.lower() for slot in Slot]

        # check if attribute is recordable
        if not isinstance(value, Component) or name not in slots:
            return
        # case the config of the same component changed
        if type(old) is type(value):
            # iterate over settings of component and find differences
            if not isinstance(old, Component):
                raise Exception(f"""The to be replaced value is of type {type(old)},
                                    which does not have `settings` implemented.""")
            new = {}
            for key in old.settings().keys():
                old_val = old.settings()[key]
                new_val = value.settings()[key]
                print(old_val, new_val)
                if new_val != old_val:
                    new[key] = new_val
            details = ConfigChanged(slot=Slot[name.upper()], changes=new)
            print(details)
        # case the component switched to a new one
        else:
            details = ComponentSet(
                slot=Slot[name.upper()],
                component=ComponentConfig(cls=type(value), settings=value.settings()),
            )
        self._history.record(source=EventSource.USER, details=details)
