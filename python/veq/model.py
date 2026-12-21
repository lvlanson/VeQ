"""Docstring."""

from torch import nn

from veq.distances.base import Distance
from veq.prototypes.labeled_prototypes import LabeledPrototypes


class ReadOut:
    """To be implemented."""


class VQModel(nn.Module):
    """Docstring."""

    def __init__(
        self,
        prototypes: LabeledPrototypes,
        distance: Distance,
        readout: ReadOut,
        *,
        record_history: bool = True,
    ) -> None:
        super().__init__()
