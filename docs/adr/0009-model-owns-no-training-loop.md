# ADR-0009 The model owns no training loop

- Status: Accepted
- Date: 2026-11-29
- Deciders: Thomas Davies

## Context
There are different conventions in how models can syntactically be trained. Looking at for instance `sklearn` models are initiated with some data and parameters and are then trained/computed by calling the `.fit()` method. Others provide a `.step` function to have most granular control over each learning step, while others expose `Trainer` objects. The decision will be about how to offer training methods to the user.

## Decision
The model itself should not contain training logic. A granular approach with a `.step` function will be prioritized. The `LearningStrategy` will expose a `.step` function, which will do a single step. Though, this will be the main functionality, it is planned to also expose shorthands such as `veq.fit` for "quick and dirty" testing of models, especially if a complete training regime is already preconfigured. The `veq.Trainer` object will also be offered as a wrapper of the `.step` function and control over epochs, schedules and early stopping. Hence, each level calls only the one below: veq.fit → veq.Trainer → strategy.step. strategy.step is a stable public API.

## Consequences
- (+) Maximal flexibility offering all 3 common approaches
- (+) Ease of use for quick testing (`veq.fit`)
- (+) Full control (`.step`)
- (-) extra coding effort

## Alternatives
- only provide `fit`: too little control and only one training regime will be provided
- only provide `step`: too much configuration for quick testing
- only provide `Trainer`: sits between the former both in advantages and disadvantages
