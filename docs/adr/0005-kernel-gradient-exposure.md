# ADR-0005: How native kernels get their gradients

- Status: accepted
- Date: 2026-11-28
- Deciders: Thomas Davies

## Context
Gradients are required for optimizing a model. Computing them requires to differentiate the loss function. Contrary to arbitrary deep neural networks with arbitrary architecture, VQ models expose a clear and straight forward path to computing the gradient, which is why it has to be decided whether the gradient will be computed by using autodiff or to hardcode them.

## Decision
The default will be that a hardcoded gradient per native operator will be provided. A user has the option to enable automatic differentiation in the Rust environment as an experimental feature. This will be enabled by `grad="analytic" | "enzyme"` where `enzyme` will be flagged as an experimental feature, since it is prone to change unexpectedly during its development. Therefore the `enzyme` feature has to be enabled at compile-time of the library. Every handwritten backward pass will be checked against a pure PyTorch implementation in CI.

## Consequences
- (+) High Flexibility in choosing how gradients are generated
- (+) Ease of use by providing sensible standards for different use cases
- (+) Higher speed by using precomputed gradients
- (+) Better mathematical insight what is computed
- (-) In special cases high level understanding is required

## Alternatives
- Enzyme: not stable yet and gives less mathematical confidence in what is computed
- PyTorch: slower runtime
