# ADR-0006: Models are composed from components; prebuilt classes are presets

- Status: Accepted, superseded in part by [ADR-0016](0016-competition-in-loss.md)
- Date: 2026-11-28
- Deciders: Thomas Davies
---
- Amended 2026-12-09 (removed competition rule as slot in model)
- Author: Thomas Davies

## Context
Previous implementations of Vector Quantizing libraries struggled in being scalable and maintainable over wide ranges of models and variants. Implementations using an inheritance approach halted extending down the model hierarchy and finally stopping development, because of the entanglement in different inheritance requirements. Therefore, it is crucial to decide on a design pattern of models, which enables flexible extensibility without compromising on ease of use.

## Decision
The composition design will be used throughout this library. A model will be composed from
- (optional) backbone, which will provide input vectors to the quantizer
- prototypes
- distance
- ~competition rule~ (moved to `Loss` and deepcopied as `_inference_rule`, set by `Strategy` at `start_run` ([ADR-0017](0017-inference-rule.md), [ADR-0019])
- readout
components. Users will be able to plugin own implementations of components. Components will be interfaced, such that they expose some predefined functionality. Those can be chosen freely but must be compatible with each other, which will be checked at build time. To allow easy usage, some default compositions will be provided. Note, GMLVQ is GLVQ with a `OmegaDistance`. A model will be composed using `veq.build(...)`. The training strategy itself will not be part of the model.

## Consequences
- (+) High flexibility in composing models to ones liking
- (+) High flexibility in inserting own components
- (+) Ease of use with default implementations
- (+) New methods can be instanced by adding a new component
- (-) High level knowledge required for composing models

## Alternatives
- Hierarchical/Inheritance: deep inheritance results in hard interfaces and lose flexibility in deep inheritance levels
- Hardcoded Classes: no flexibility
