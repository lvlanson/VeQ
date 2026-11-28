# ADR-0003: Expose kernels as PyTorch custom operators with autograd

- Status: accepted
- Date: 2026-11-28
- Deciders: Thomas Davies

## Context
VeQ models must integrate with PyTorch: be trained with torch optimizers,
be combined with backbones (e.g. a CNN feeding GLVQ), be saved and
restored, and benefit from `torch.compile`. Kernels written in Rust
(ADR-0002) are unknown to PyTorch: it cannot differentiate them, infer
their output shape, or dispatch them to the right device.

## Decision
Each native kernel is registered as a PyTorch custom operator via
`torch.library` (namespace `veq::`, e.g. `veq::sq_euclidean`):
- `custom_op` wraps the Rust implementation,
- `register_autograd` provides the hand-written analytic backward,
- `register_fake` describes output shape/dtype without computing it.

Tensors are passed between PyTorch and Rust via DLPack (zero-copy, CPU and GPU).

Alternatives considered:
- Plain function call via NumPy: copies data, CPU only, no gradients.
- `torch.autograd.Function`: gradients work, but the op stays opaque to
  `torch.compile` and export tooling.

## Consequences
- (+) VeQ ops behave like native torch ops: autograd, `torch.compile`,
  device dispatch, serialization.
- (+) Every op is testable with `torch.autograd.gradcheck` against the
  pure-torch reference.
- (+) No data copies between PyTorch and Rust.
- (−) Some registration boilerplate per op (op, fake, autograd).
- (−) Requires `torch.library` APIs, so the minimum is torch >= 2.4.
- (−) The approach is validated only once the first op (squared Euclidean) is built.
