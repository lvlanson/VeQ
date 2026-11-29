# ADR-0008: gradient training and update rules are separate strategies

- Status: Accepted
- Date: 2026-11-29
- Deciders: Thomas Davies

## Context
VQ models are usually considered as interpretable models because of their intuitive approach of learning a model. Therefore, in some designs of models the update rules are designed intuitively aswell and has therefore no mathematical convergence guarantees. Those models are then referred as heuristical models, since by experience we see consistently good results. Other models, with mathematical guarantees usually define a locally differentiable cost function, such that SGD can be applied for optimization, i.e. minimizing the loss. The library is required to handle both cases and to expose only the required context to pytorch. Further, learning strategies can be highly flexible, i.e. that each component will have their own learning rate.

## Decision
A `LearningStrategy` is an interface which will expose a `.step(model, batch)` function, such that the learning strategy will live outside of the Model. It will comprise of `GradientStrategy(loss, optimizer)` and an `UpdateRuleStrategy(rule, schedule)` where the latter is the case that the update is determined by a heuristical method. `UpdateRuleStrategy` will update its prototypes under `torch.no_grad()` to avoid this part to be recorded in the autograd graph. Strategies can therefore be swapped during training. Each component will expose a `lr_scale` parameter to the optimizer, which in turn will allow to train each component with a different learning rate.


## Consequences
- (+) High flexibility in composing models for different learning concepts (complex `GradientStrategies` or heuristcal approaches)
- (+) Good interfacing with pytorch and autograd
- (+) loss and solver are separated
- (-) Higher configuration effort required
- (-) Higher implementation effor required
- (-) two codepaths to test

## Alternatives
- Mask everything inside `loss.backward()`:
    - mathematically questionable, as soon as learning rate optimizers are used, which will try to read the loss as gradient based entity
    - Confusing and non-reflective naming of learning approach
