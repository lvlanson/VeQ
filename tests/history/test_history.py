"""Unittest for `History` related implemtation."""

import torch

from veq.component import ComponentConfig
from veq.distances.euclidean import EuclideanDistance
from veq.history import ComponentSet, EventSource, History, HistoryEvent, Slot
from veq.prototypes.labeled_prototypes import LabeledPrototypes
from veq.readouts import WinnerLabel


def test_record() -> None:
    """Testing if history record events correctly."""

    history = History()

    source = EventSource.USER
    details = ComponentSet(
        slot=Slot.DISTANCE, component=ComponentConfig(EuclideanDistance, {})
    )
    history.record(source, details)

    assert len(history) == 1
    assert history.events[0].details == details
    assert history.events[0].source == source


def test_order() -> None:
    """Testing if history keeps its order correctly."""

    history = History()
    source_1 = EventSource.USER
    details_1 = ComponentSet(
        slot=Slot.PROTOTYPES,
        component=ComponentConfig(
            cls=LabeledPrototypes,
            settings={"distribution": torch.rand((3, 3)), "dim": 3},
        ),
    )

    source_2 = EventSource.USER
    details_2 = ComponentSet(
        slot=Slot.READOUT, component=ComponentConfig(cls=WinnerLabel, settings={})
    )

    source_3 = EventSource.TRAINING
    details_3 = ComponentSet(
        slot=Slot.DISTANCE,
        component=ComponentConfig(cls=EuclideanDistance, settings={}),
    )

    history.record(source_1, details_1)
    history.record(source_2, details_2)
    history.record(source_3, details_3)

    assert len(history) == 3

    sources = [source_1, source_2, source_3]
    details = [details_1, details_2, details_3]

    for event, source, detail in zip(history, sources, details, strict=True):
        assert event.details == detail
        assert event.source == source


def test_history_disabled() -> None:
    """Testing that nothing is recorded when history is disabled."""

    history = History(enabled=False)

    source = EventSource.USER
    details = ComponentSet(
        slot=Slot.DISTANCE, component=ComponentConfig(EuclideanDistance, {})
    )
    history.record(source, details)

    assert len(history) == 0


def test_component_slot() -> None:
    """Test if slot is correctly added to `ComponentSet`"""
    cs = ComponentSet(
        slot=Slot.DISTANCE, component=ComponentConfig(EuclideanDistance, {})
    )
    assert cs.slot == Slot.DISTANCE


def test_type_history_events() -> None:
    """Test if history.events is a tuple."""

    history = History(enabled=False)

    source = EventSource.USER
    details = ComponentSet(
        slot=Slot.DISTANCE, component=ComponentConfig(EuclideanDistance, {})
    )
    history.record(source, details)

    assert isinstance(history.events, tuple)


def test_history_item_getter() -> None:
    """Test history[num] returns history event as shorthand."""

    history = History(enabled=True)

    source = EventSource.USER
    details = ComponentSet(
        slot=Slot.DISTANCE, component=ComponentConfig(EuclideanDistance, {})
    )
    history.record(source, details)

    assert isinstance(history[0], HistoryEvent)


def test_seed_recording():
    """Test recording an event stores a set seed correctly."""
    torch.manual_seed(seed=43)

    history = History()
    source = EventSource.USER
    details = ComponentSet(
        slot=Slot.DISTANCE, component=ComponentConfig(EuclideanDistance, {})
    )
    history.record(source, details)

    assert history[0].seed == 43


def test_different_seed_recordings():

    torch.manual_seed(seed=43)
    history = History()
    source_1 = EventSource.USER
    details_1 = ComponentSet(
        slot=Slot.PROTOTYPES,
        component=ComponentConfig(
            cls=LabeledPrototypes,
            settings={"distribution": torch.rand((3, 3)), "dim": 3},
        ),
    )
    history.record(source=source_1, details=details_1)

    torch.manual_seed(seed=1337)
    source_2 = EventSource.USER
    details_2 = ComponentSet(
        slot=Slot.READOUT, component=ComponentConfig(cls=WinnerLabel, settings={})
    )
    history.record(source=source_2, details=details_2)

    assert history[0].seed == 43
    assert history[1].seed == 1337
