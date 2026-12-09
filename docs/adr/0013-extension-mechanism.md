# ADR-0013: Extension: abstract base classes, flags, builder, registry

- Status: Accepted
- Date: 2026-11-29
- Deciders: Thomas Davies
- Author: Claude
---
- Amended: 2026-12-03 (abstract base classes are allowed to inherit more than one level)
- Author: Thomas Davies
---
- Amended: 2026-12-09 (decision 2, checking via instanceof)
- Author: Thomas Davies

## Context
Users and partner labs must be able to add components without changing VeQ. Components must fit together ([ADR-0007](0007-slot-contracts.md)), the fit must be checked before training, and custom components must survive saving and loading ([ADR-0011](0011-file-format-saving.md)).

## Decision
1. **Abstract base classes.** One per slot (`Prototypes`, `Distance`, `Competition`, `Readout`, `Loss`, `UpdateRule`, `Initializer`), each an `nn.Module` + `ABC` with few abstract methods and shared defaults (`config()`, `project_()`, `lr_scale`). `Strategy` is a plain ABC. Hierarchies are one level deep on classes: `OmegaDistance` subclasses `Distance`, never `SquaredEuclidean`, but abstract classes can inherit on more levels: `SupervisedLoss` subclasses `Loss`, `SupervisedCompetition` subclasses `Competition`, `UnsupervisedLoss` subclasses `Loss`, `UnsupervisedCompetition` subclasses `Competition`.
2. **Typed flags.** Components declare what they require and provide, e.g. `accepts = (RelationalPrototypes,)` or the `CompetitionResult` fields a loss reads. `GradientStrategy` checks via `isinstance` if is `SupervisedLoss` or `UnsupervisedLoss` (no string checking)
3. **Builder.** `veq.build(...)` checks the flags once and raises a clear error on a mismatch. Every choice is written into the saved config, so loading never re-runs the flag logic. `model.describe()` reports what was chosen.
4. **Registry.** `@veq.register(Slot.DISTANCE, "mylab.tangent")` gives a component a stable name. Unregistered components work, but saving them raises a clear error explaining how to register. Built-ins live under `veq.`.
5. Automatic plugin discovery via Python entry points is deferred to a later stage.

## Consequences
- (+) New components need no change to VeQ
- (+) Incompatible combinations fail at build time, not during training
- (+) Autocompletion and type checking for flags
- (+) Saved files reference names, never code
- (-) Plugin packages must be imported before `veq.load` until entry points exist

## Alternatives
- String flags: typos found only at runtime, no autocompletion.
- Deep hierarchies: reintroduce the combination problem of ADR-0006.
- Saving unregistered components by pickling: unsafe (ADR-0011).
