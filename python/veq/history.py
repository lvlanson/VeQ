"""Implementation of history related components."""

from abc import ABC
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum, auto

import torch

from veq.component import ComponentConfig


class EventSource(Enum):
    """Caller of the history recording."""

    USER = auto()
    TRAINING = auto()


class Slot(Enum):
    """Slot of history recording."""

    PROTOTYPES = auto()
    DISTANCE = auto()
    READOUT = auto()


@dataclass(frozen=True)
class ComponentSet(ABC):
    """If a component is set/initialized it is recorded.

    Attributes:
        slot: which component slot is set as enumeration `Slot`
        component: the configuration of the component provided by the
                   config() method of `Component`s as type `ComponentConfi`
    """

    slot: Slot
    component: ComponentConfig


@dataclass(frozen=True)
class ConfigChanged(ABC):
    """If a component changed its settings it is recorded.

    Attributes:
        slot: which component slot is changed as enumeration `Slot`
        changes: dictionary saving the component name and the changes set
                 in a tuple
    """

    slot: Slot
    changes: dict[str, tuple[object, object]]  # {name: (old, new)}


@dataclass(frozen=True)
class InferenceRuleSet(ABC):
    """If the inference rule of a model is changed it is recorded.

    Attributes:
        rule: the configuration of the inference rule as `Componentconfig`
    """

    rule: ComponentConfig


@dataclass(frozen=True)
class TrainingRun(ABC):
    """Training runs are recorded.

    Attributes:
        strategy: the used strategy is stored with its `ComponentConfig`
        epochs: epochs used for a training run are stored (optional for now)
                _this might change in future for a more deliberate recording of
                training procedures._
        seed: random seed used by pytorch (either set directly or indirectly)
    """

    strategy: ComponentConfig
    epochs: int | None


EventDetails = ComponentSet | ConfigChanged | InferenceRuleSet | TrainingRun


@dataclass(frozen=True)
class HistoryEvent:
    """A history event which is recorded.

    Attributes:
        kind: what is the source/reason of the event as `EventKind`
              `EventKind.COMPONENT_SET`
              `EventKind.CONFIG_CHANGED`
              `EventKind.INFERENCE_RULE_SET`
              `EventKind.TRAINING_RUN`
        source: which component causes the record as `EventSource`
                `EventSource.USER`
                `EventSource.TRAINING`
        timestamp: time of the recording as `datetime`
        details: enumeration of the kind as
                `EventDetails` (`ComponentSet`, `ConfigChanged`, `InferenceRuleSet`,
                `TrainingRun`)
        seed: the seed which torch holds at the time of recording the event as `int`
    """

    source: EventSource
    timestamp: datetime
    details: EventDetails
    seed: int


class History:
    """Managing class for recording and storing histories.

    Attributes:
        events: list of events recorded over time `list[HistoryEvent]`
        enabled: whether history recording is enabled or not as `bool`
    """

    _events: list[HistoryEvent]
    _enabled: bool

    def __init__(self, enabled: bool = True):
        """Constructor for `History`.

        Arguments:
            enabled: If history recording is enabled or not as `bool`
        """
        self._enabled = enabled
        self._events = list()

    @property
    def enabled(self) -> bool:
        """Wrapper for enabled attribute.

        Returns: if recording is enabled as `bool`
        """
        return self._enabled

    @property
    def events(self) -> tuple[HistoryEvent, ...]:
        """Wrapper for events attrbiute.

        Returns: list of events as `list[HistoryEvent]`
        """
        return tuple(self._events)

    def record(self, source: EventSource, details: EventDetails) -> None:
        """Record a `HistoryEvent`.

        Args:
            source: the source of the requested record as `EventSource`
            details: the details of the recording as `EventDetails`
        """
        if not self._enabled:
            return
        event = HistoryEvent(
            source=source,
            timestamp=datetime.now(tz=timezone.utc),
            details=details,
            seed=torch.initial_seed(),
        )
        self._events.append(event)

    def __len__(self) -> int:
        """Returns the number of recorded `HistoryEvent`s."""
        return len(self._events)

    def __iter__(self) -> Iterator[HistoryEvent]:
        """Iterator for `History`."""
        return self._events.__iter__()

    def __getitem__(self, id: int) -> HistoryEvent:
        """Return HistoryEvents from History.events as shorthand."""
        if id >= len(self):
            raise IndexError(
                f"Index of HistoryEvents exceeded with length of {len(self._events)}."
            )
        return self.events[id]
