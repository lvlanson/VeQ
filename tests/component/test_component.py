"""Tests for the Component class."""

import pytest
import torch
from torch import nn

from veq.component import Component


class ExampleComponent(Component):
    def __init__(self, dim: int = 3):
        super().__init__()
        self.dim = dim
        self.weights = nn.Parameter(torch.ones(dim))

    def settings(self) -> dict[str, object]:
        """Returns settings of the component as dictionary."""
        return {"dim": self.dim}


def test_replace_without_arguments():
    """Using .replace() without arguments returns a new
    object with equal weights."""
    component = ExampleComponent()
    replaced = component.replace()
    assert replaced is not component
    assert torch.equal(component.weights, replaced.weights)


def test_replace_different_dimension():
    """.replace() with incompatible dimensions produces a ValueError
    unless keep_weights=False."""
    component = ExampleComponent(dim=3)
    with pytest.raises(ValueError):
        component.replace(dim=5)

    replaced = component.replace(dim=5, keep_weights=False)

    assert replaced.dim == 5


def test_replace_does_not_modify_original():
    """.replace() does not modify the original object."""
    component = ExampleComponent(dim=3)

    original_weights = component.weights
    original_dim = component.dim

    component.replace(dim=5, keep_weights=False)

    assert component.dim == original_dim
    assert torch.equal(component.weights, original_weights)
