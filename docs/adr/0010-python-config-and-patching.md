# ADR-0010: Configuration and patching in Python

- Status: Accepted
- Date: 2026-11-29
- Deciders: Thomas Davies

## Context
Models can be configured in a variety of ways, either by providing external config files, or by defining how objects are instanced from class constructors. Further, by previous records the main functionality will be implemented in rust. Users should be able to write their own functionality to patch models to their liking for research.

## Decision
Models will be instantiated by configuration via the constructor of the model, i.e. `veq.build(...)` or a preset `GLVQ(distance=..., prototypes=...)`. The patching can be done in PyTorch, but will switch to a full PyTorch processing, since the Rust kernels wont be aware of changes. Own implementations can also be done in Rust for technically sophisticated users. Interfacing will guarantee for seamless operability. Standard parameters will be provided to quickly instantiate models.

## Consequences
- (+) Ease of use and clear instantiation
- (+) Flexibility with user-driven patching
- (+) Experimenting requires only python
- (+) Type-checked configurations
- (-) Patched models lose the speed of rust implementations
- (-) Configs are not readable by non-python tools

## Alternatives
- Config files (YAML/JSON): no type checking, cumbersome, not checked by linting
- No patching: big bar to implement own components
