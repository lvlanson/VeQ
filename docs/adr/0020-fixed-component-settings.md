# ADR-0020: Fixing component settings at initialization

- Status: Accepted
- Deciders: Thomas Davies
- Date: 2026-12-09
- Author: Thomas Davies
- Related: [ADR-0011](0011-file-format-saving.md), [ADR-0013](0013-extension-mechanism.md), [ADR-0018](0018-model-history.md)

## Context
Allowing models to be saved ([ADR-0011](0011-file-format-saving.md), [ADR-0013](0013-extension-mechanism.md)) requires the components to be consistens and register changes. To avoid having complex signal/receiver designs or other methods of registering changes, changes must be registered by the environment, to record them properly. This is also required for recording the `HistoryEvent`s ([ADR-0018](0018-model-history.md)).

## Decision
1. components parameters can only be set at initialization, e.g. `__init__`.
2. the `replace(**overrides)` method from a component builds a new component from the same class
    - only parameters which are put into `replace` will be set, others will be kept
3. slot assignments will record changes via `__setattr__`
    - recorded as `CONFIG_CHANGED` with `ConfigChanged(slot, changes={name: (old, new)})`

## Consequences
- (+) every change is properly registered at model level
- (+) no hidden mutation
- (+) no complex signalling
- (-) changes create new objects
- (-) old references dangling can create confusion

## Alternatives
- components report changes to the model (signaling)
- manual recording
- no recording
