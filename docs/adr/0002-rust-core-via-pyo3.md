# ADR-0002: Implement the compute core in Rust via PyO3 and maturin

- Status: accepted
- Date: 2026-11-28
- Deciders: Thomas Davies

## Context
 We opt for a Rust implementation because it is an upcoming language which allows for very fast and memory safe code execution. A rust implementation is expected to perform better than a pure PyTorch implementation. Since lots of development is done in Rust nowadays it makes sense to have a strong Rust codebase to possibly integrate it into other Rust environments.

## Decision
Implementation will be in Rust because of memory-safety, execution speed and its good integration with Python.
The crate `veq-core` will expose the rust Kernels to the Python space via PyO3 and is built into wheels with maturin.
The public API will be distributed in Python

Alternatives considered:
- C++:
    - too error prone and huge language landscape
- Cython/Numba:
    - moving away from C for memory safety
    - numba integrates badly
- pure PyTorch:
    - creating own kernels for better compatability for own architecture
    - some counter implementations will be given in pytorch


## Consequences

- (+) memory safety
- (+) cutting edge development
- (+) integration into other rust environments
- (+) speed
- (-) verbosity of the language
- (-) less spread among developers
