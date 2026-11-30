# `veq` package layout

This folder contains the Python implementation of VeQ. Its layout follows the
**slot architecture** (ADR-0013): a VQ model is assembled from four
interchangeable slots, and each slot has its own subpackage.

```mermaid
classDiagram
    direction TB

    class VQModel {
        <<nn.Module>>
        +prototypes: Prototypes
        +distance: Distance
        +competition: Competition
        +readout: Readout
        +forward(x) CompetitionResult
        +predict(x) Tensor
    }

    class Prototypes {
        <<abstract>>
        +forward() (W, labels)
    }
    class Distance {
        <<abstract>>
        +forward(x, W) Tensor
    }
    class Competition {
        <<abstract>>
        +forward(D, labels) CompetitionResult
    }
    class Readout {
        <<abstract>>
        +forward(result) Tensor
    }

    class CompetitionResult {
        <<frozen dataclass>>
        +distances: Tensor
        +winners: Tensor
        +d_plus: Tensor | None
        +d_minus: Tensor | None
    }

    class LabeledPrototypes
    class SquaredEuclidean
    class WinnerTakesAll
    class NearestPrototypeLabel
    class GLVQLoss {
        +forward(result, y) Tensor
    }

    VQModel *-- Prototypes
    VQModel *-- Distance
    VQModel *-- Competition
    VQModel *-- Readout

    Prototypes <|-- LabeledPrototypes
    Distance <|-- SquaredEuclidean
    Competition <|-- WinnerTakesAll
    Readout <|-- NearestPrototypeLabel

    Competition ..> CompetitionResult : produces
    Readout ..> CompetitionResult : reads
    GLVQLoss ..> CompetitionResult : reads
```

## Data flow

```
x ─► Distance(x, W) ─► D ─► Competition(D) ─► CompetitionResult ─► Readout ─► ŷ
          ▲                                          │
     Prototypes ─► W, labels                         └─► Loss (training only)
```

## Folder layout

| Folder | Contents |
|---|---|
| `core/` | Shared building blocks: `CompetitionResult`, typed flags (enums), the component registry and `veq.build`. |
| `prototypes/` | Where prototypes live and how they are initialised. |
| `distances/` | Dissimilarity measures between data and prototypes. |
| `competitions/` | Turn distances into a `CompetitionResult` (e.g. winner-takes-all). |
| `readouts/` | Turn a `CompetitionResult` into a prediction. |
| `losses/` | Cost functions that read a `CompetitionResult`. |
| `models/` | `VQModel` and presets such as `GLVQ`, which are just fixed slot choices. |

## Rules

- **One abstract base class per slot**, in that slot's `base.py`. Inheritance is
  one level deep: a new distance subclasses `Distance`, never another distance.
- **One concrete component per file**, next to its `base.py`. Adding a component
  never requires changing an existing file.
- **Flags are types, never strings** (enums or classes), so editors can autocomplete them.
- **Components are registered** with `@veq.register(Slot.DISTANCE, "lab.name")`
  so that saved models can find them again (ADR-0011).
- `tests/` mirrors this folder one-to-one.
