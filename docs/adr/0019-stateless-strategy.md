# ADR-0019: Strategy is stateless

- Status: Accepted
- Date: 2026-12-09
- Deciders: Thomas Davies
- Related: [ADR-0008](0008-separation-gradient-and-training.md), [ADR-0016](0016-competition-in-loss.md), [ADR-0017](0017-inference-rule.md), [ADR-0018](0018-model-history.md)
- Author: Thomas Davies

## Context
Since the `Competition` lives inside the `Loss` and the gradient computed by the `Loss` is separated from the model ([ADR-0008](0008-separation-gradient-and-training.md), [ADR-0016](0016-competition-in-loss.md)), a handover of the `Competition` to the model has been designed. The `Strategy` could in fact be tied to the model, such that the model shares the same `Competition` as the `Strategy` used. This can create interdependencies, which are prone to misconceptions what the model actually does and how it is trained.

## Decision
1. the `Strategy` will be stateless
    - there won't be direct link of the `Strategy` to the `VQModel`, the `VQModel` does not directly know about the `Strategy` and vice cersa
2. a run starts with the function call `start_run(model, strategy, details)` where a deep copy of the `Competition` to the model is done
3. `veq.Trainer` and `veq.fit` are wrappers which abstract some depth of the configuration, hence they themselves call the `start_run` function

## Consequences
- (+) one strategy can be used for many models (independece)
- (+) inderdepence between `Strategy` and `VQModel` lifted
- (+) `Strategy` can be tested easily, because its closed/independent
- (-) low-level model config requires `start_run` call (otherwise model is not updated)

## Alternatives
- binding the model to a strategy as hidden state
- bind the `start_run` to the `Trainer` (low level approach would require to use `Trainer`)
