# ADR-0004: A pure-PyTorch reference backend

- Status: accepted
- Date: 2026-11-28
- Deciders: Thomas Davies

## Context

Since the main functionality is provided by a Rust implementation, an independent PyTorch comparison is required. Therefore it has to be decided whether also a native PyTorch implementation for some functionality should be provided. This is for important to check correct computation of the Rust implementation over the direct PyTorch computation and also to allow custom implementations of composite functionality of the models

## Decision

Every operator will be implemented in Rust and PyTorch. The Rust kernel will be configured to be the default kernel. The user can pass `backend=` to change the kernel, or simply add self implemented PyTorch functionality to enable it. The CI (Continuous Integration) will test the correctness of the Rust implementation against the PyTorch version. If no rust version can be used, the PyTorch implementation will be the fallback.

## Consequences

- (+) High flexibility by allowing also PyTorch implementation, given Rust is unknown to the end-user
- (+) Correctness Testing of Gradients
- (+) Option for high performance (Rust)
- (-) Every component needs to be implemented twice
- (-) Possibly too many options for end-users
    - (+/-) default choice from library will mitigate this effect
- (-) versions must be kept in sync

## Alternatives considered:
- Rust only: no independent check of hand-written gradients; no fallback
  on unsupported platforms; contributors must know Rust.
- PyTorch only: no custom high-performance kernels (see ADR-0002).
