# ADR-0015: Regularization is optional and set on the strategy

- Status: Accepted
- Date: 2026-11-29
- Deciders: Thomas Davies
- Author: Claude

## Context
Some methods benefit from regularization, e.g. the log det(ΩΩᵀ) term for GMLVQ (Schneider et al. 2010). It is rarely used, so it must cost nothing when off.

## Decision
- Components may implement an optional `regularizer()` returning a scalar term R.
- `GradientStrategy` adds Σ λᵢ·Rᵢ to the loss only for terms the user enables, e.g. `GradientStrategy(..., regularizers={Slot.DISTANCE: 0.01})`. Off by default.
- λ lives on the strategy, because all learning logic lives there (ADR-0008).
- `UpdateRuleStrategy` has no loss, so regularization does not apply. Constraints use `project_()` ([ADR-0007](0007-slot-contracts.md)).

## Consequences
- (+) Zero cost when unused
- (+) The regularizer travels with its component; λ stays training configuration
- (-) Not available for update-rule methods

## Alternatives
- Regularization built into each loss: duplicated per loss, cannot combine freely.
- λ on the component: mixes training configuration into the model and the saved file.
