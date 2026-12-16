from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing_extensions import Self
from typing import Mapping

import torch
from torch import nn

@dataclass(frozen=True)
class ComponentConfig:

    """
    The dataclass containing the configuration of the Component, component mapping and the Component version.

    Attributes:
        cls:     
        settings:
        schema: version as int
    """

    cls: type
    settings: Mapping[str, object]
    schema: int = 1 

class Component(nn.Module, ABC):

    """
    Base abstraction for recording component configuration in history.

    Attributes:
        schema: version as int
    """

    schema: int = 1

    @abstractmethod
    def settings(self) -> dict[str, object]:
        """ Description """
        pass 

    def config(self) -> ComponentConfig:
        """ Returns the configuration of the component, as ComponentConfig. """

        return ComponentConfig(
                cls = type(self),
                schema = self.schema,
                settings = self.settings())

    def replace(self, *, keep_weights: bool = True, **overrides) -> ComponentConfig:
        """Replace one or more settings of Component. """

        merged = self.settings().copy()
        merged.update(overrides)
        new = type(self)(**merged)
        if keep_weights: 
            try:
                new.load_state_dict(self.state_dict())
            except ValueError: 
                print("Wrong dimensions. Try keep_weights = False.")
        return new





