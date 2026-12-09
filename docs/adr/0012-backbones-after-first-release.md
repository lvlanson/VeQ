# ADR-0012: Backbones follow soon after the first release

- Status: Accepted
- Date: 2026-11-29
- Deciders: Thomas Davies
- Author: Claude

## Context
Combining VQ models with feature extractors (CNNs, transformers) is a core requirement. Backbones bring their own questions: joint training, freezing, BatchNorm behaviour, shape inference and saving of large weights. Solving them in v0.1 would delay the first release.

## Decision
Backbones are not part of v0.1. The Backbone slot exists from the start (identity by default), so adding backbones later changes neither the model structure nor the `.veq` format ([ADR-0011](0011-file-format-saving.md)).
- A backbone is any `nn.Module`. The first supported form is VeQ as a head: `nn.Sequential(net, veq.heads.GLVQHead(...))`. Passing the backbone into the slot (`GLVQ(..., backbone=net)`) may follow later.
- Freezing uses `veq.freeze(net)` and `veq.unfreeze(net)`. They set `requires_grad` and keep a frozen backbone in eval mode even when `model.train()` is called, so BatchNorm statistics stay fixed.
- Joint training uses optimizer parameter groups with `lr_scale` ([ADR-0008](0008-separation-gradient-and-training.md)).
- Shapes are fixed by an explicit `model.initialize(sample_batch)`, never by lazy initialization.

## Consequences
- (+) v0.1 ships sooner, without design debt
- (+) Heads work with any PyTorch network
- (+) Freezing is one call and handles BatchNorm correctly
- (-) Users needing backbones must wait for a later release or wire them manually

## Alternatives
- Backbones in v0.1: delays the release for a feature the first methods don't need.
- Only `requires_grad_(False)`: easy to get wrong (BatchNorm, `model.train()`).
- Lazy shape inference: made sub-module replacement unreliable in Flax Linen.
