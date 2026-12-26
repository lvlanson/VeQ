"""Docstring."""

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
    """Docstring."""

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
        """Docstring."""
        super().__init__()
        self._history = History(enabled=record_history)
        self.distance = distance
        self.prototypes = prototypes
        self.readout = readout

        self._inference_rule = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Docstring."""
        return self.distance(x, self.prototypes())

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Docstring."""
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
        """Docstring."""
        details = InferenceRuleSet(
            rule=ComponentConfig(cls=type(rule), settings=rule.settings())
        )
        self._history.record(source, details)
        self._inference_rule = rule

    def set_inference_rule(self, rule: UnsupervisedCompetition) -> None:
        """Docstring."""
        self._set_inference_rule(rule, source=EventSource.USER)

    @property
    def inference_rule(self) -> UnsupervisedCompetition | None:
        """Docstring."""
        return self._inference_rule

    @property
    def history(self) -> History:
        """Docstring."""
        return self._history

    def _record_training_run(self, details: TrainingRun) -> None:
        """Docstring."""
        self.history.record(EventSource.TRAINING, details)

    @override
    def __setattr__(self, name: str, value: torch.Tensor | nn.Module) -> None:
        """Docstring."""
        # check if component is initialized
        try:
            old = self.__getattr__(name)
        except Exception:
            old = None
        super().__setattr__(name, value)

        # recordable attributes
        slots = [str.lower(slot.name) for slot in Slot]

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
                if new_val != old_val:
                    new[key] = new_val
            details = ConfigChanged(slot=Slot[str.upper(name)], changes=new)
        # case the component switched to a new one
        else:
            details = ComponentSet(
                slot=Slot[str.upper(name)],
                component=ComponentConfig(cls=type(value), settings=value.settings()),
            )
        self._history.record(source=EventSource.USER, details=details)
