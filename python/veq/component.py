"""Base component class as base for any component."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass

from torch import nn
from typing_extensions import Self


@dataclass(frozen=True)
class ComponentConfig:
    """The dataclass containing configuration of a component.

    Attributes:
        cls: contains information about what class it is
        settings: contains the settings of that object
        schema: version as int
    """

    cls: type
    settings: Mapping[str, object]
    schema: int = 1


class Component(nn.Module, ABC):
    """Base abstraction for recording component configuration in history.

    Attributes:
        schema: version as int
    """

    schema: int = 1

    @abstractmethod
    def settings(self) -> dict[str, object]:
        """Returns settings of the component as dictionary."""
        pass

    def config(self) -> ComponentConfig:
        """Returns the configuration of the component, as ComponentConfig."""
        return ComponentConfig(
            cls=type(self), schema=self.schema, settings=self.settings()
        )

    def replace(self, *, keep_weights: bool = True, **overrides) -> Self:
        """Replace one or more settings of Component."""
        merged = deepcopy(x=self.settings())
        merged.update(overrides)
        new = type(self)(**merged)
        if keep_weights:
            try:
                new.load_state_dict(self.state_dict())
            except RuntimeError as err:
                raise ValueError("Wrong dimensions. Try keep_weights = False.") from err
        return new
