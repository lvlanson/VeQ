# VeQ Architecture Design

Author: Thomas Davies
Date: 5-12-2026

The architecture is derived from the ADR which can be conveniently read at https://lvlanson.github.io/VeQ/.

## 1. General Design
A `VQModel` will be a composition from different components (ADR-0006). Each component will be called a **slot** and the interaction between slots will be called a **contract** (ADR-0007). Any *Vector Quantizer* (VQ) can be composed from training and inference components (though they are related):
- Training & Inference:
  1. `Prototypes` - Set (`Tensor`) of prototypes
  2. `Distance` - Dissimilarity function, determining the dissimilarity between prototypes and data
- Exclusively Inference:
  1. `UnsupervisedCompetition` - Rule determining the vector quantization competition outcome
    - will be set by `start_run` and deep copied from the `Strategy` (ADR-0017)
  2. `Readout` - Associating labels with the competition outcome, i.e. prediction

All of the base components will be typed as *abstract base classes* (`ABC`). `ABC`s are allowed to inherit other `ABC`s, but concrete classes are only allowed to subclass an abstract class and never another concrete class (ADR-0013). Since some of the VQ models are heuristic and don't follow a stochastic gradient descent (SGD) approach, i.e. they don't expose a differentiable loss function, the Loss component will own the `Competition` (ADR-0016), while heuristic models will fallback to an `UpdateRuleStrategy` instead of the `Loss` (ADR-0008).

Further, the model is responsible to record the history (ADR-0018) of how it is configured and trained. Any changes will be recorded as `list<HistoryEvent>`, where `HistoryEvent` will be further specified in 4.

```mermaid
classDiagram
    direction TB

    class VQModel {
        <<nn.Module>>
        +prototypes: Prototypes
        +distance: Distance
        +readout: Readout
        -_inference_rule: UnsupervisedCompetition
        +history: History
        +forward(x) Tensor
        +set_inference_rule(rule) None
        -_set_inference_rule(rule, source) None
        +predict(x) Tensor
    }

    class Prototypes {
        <<abstract Component>>
        +n_prototypes: int
        +dim: int
        +forward() Tensor
    }
    class Distance {
        <<abstract Component>>
        +forward(x, w) Tensor
    }
    class Readout {
        <<abstract Component>>
        +forward(result, prototype_labels) Tensor
    }
    class UnsupervisedCompetition {
        <<abstract Component>>
        +forward(distances) CompetitionResult
    }

    VQModel *-- Prototypes
    VQModel *-- Distance
    VQModel *-- Readout
    VQModel *-- UnsupervisedCompetition : _inference_rule (deep copy)
```

To give every component of the model and training a uniform behavior for recording configurations, everything (except strategy) will inherit from `Component` such that a history can be easily recorded (ADR-0020).
```mermaid
classDiagram
    direction TB

    class Component {
        <<abstract nn.Module>>
        +schema: int
        +settings()* dict
        +config() ComponentConfig
        +replace(keep_weights, overrides) Self
    }
    class ComponentConfig {
        <<frozen dataclass>>
        +cls: type
        +schema: int
        +settings: dict
    }
    class Prototypes {
        <<abstract>>
    }
    class Distance {
        <<abstract>>
    }
    class Competition {
        <<abstract>>
    }
    class Loss {
        <<abstract>>
    }
    class Readout {
        <<abstract>>
    }

    Component ..> ComponentConfig : config()
    Component <|-- Prototypes
    Component <|-- Distance
    Component <|-- Competition
    Component <|-- Loss
    Component <|-- Readout
```

## 2. Loss Architecture
  The `Loss` exposes the optimization logic and the inference `Competition` logic to the model. The `Loss` sits in the `Strategy` (ADR-0008, ADR-0016) and is built as
- `Loss` the main class
  - general loss contains `loss.competition: Competition`
  - loss is a generalization of `SupervisedLoss` and `UnsupervisedLoss`, but not `forward` method to have explicit variants (supervised, unsupervised) (ADR-0016)
    - `SupervisedLoss.forward` takes labels `y` as input
    - `UnsupervisedLoss.forward` does not take labels `y` as input
    - `SemiSupervisedLoss` needs to be thought of at some later point
  - different classes can be derived from the general `Loss`
    - `GLVQLoss` or `LVQ1Loss` for `SupervisedLoss` used in GLVQ, LVQ1 etc.
    - `NeuralGasLoss` for `UnsupervisedLoss` specifically for Neural Gas

```mermaid
classDiagram
    direction TB

    class Loss {
        <<abstract>>
        +competition: Competition
        +inference_rule() UnsupervisedCompetition
    }
    class UnsupervisedLoss {
        <<abstract>>
        +forward(distances) Tensor
    }
    class SupervisedLoss {
        <<abstract>>
        +forward(distances, y, prototype_labels) Tensor
    }
    class NeuralGasLoss
    class GLVQLoss
    class LVQ1Loss

    class Ranking
    class ClosestCorrectAndWrong
    class WinnerTakesAll

    Loss <|-- UnsupervisedLoss
    Loss <|-- SupervisedLoss
    UnsupervisedLoss <|-- NeuralGasLoss
    SupervisedLoss <|-- GLVQLoss
    SupervisedLoss <|-- LVQ1Loss

    NeuralGasLoss *-- Ranking : owns
    GLVQLoss *-- ClosestCorrectAndWrong : owns
    LVQ1Loss *-- WinnerTakesAll : owns
```

## 3. Competition Architecture
The `Competition` sits inside the `Loss` (ADR-0016) and produces a `CompetitionResult` which will be passed to the `Readout` later on. Since the loss would otherwise compute the competition a second time, the `Competition` lives inside the `Loss` (ADR-0016). The `Competition` logic can differ between `Readout` and `Loss`. Take for instance `GLVQ`, which during optimization uses the `ClosestCorrectAndWrong` logic, while during inference it simply computes the `WinnerTakesAll` rule. Therefore a `Competition` owns the `Competition.inference_rule()`. In the case that the `Competition` for optimization matches with the `Competition` for readout, the `Competition.inference_rule()` simply returns `self` (ADR-0017).
- `Competition` attribute of `Loss`
  - competition can inherit to other abstract base classes such as `SupervisedCompetition` and `UnsupervisedCompetition`
  - possible `Competition`s for optimization can be `ClosestCorrectAndWrong` (GLVQ),  `Ranking` (Neural Gas)
  - possible `Competitions` which serve for optimization (heuristic) and `Readout` is `WinnerTakesAll`
- `Competition`s compute a `CompetitionResult`
  - the `CompetitionResult` is used for optimizing the models and where the `Readout` computes its prediction from
    - it holds the distance `Tensor` (ADR-0007) and the winner information of the competition

```mermaid
classDiagram
    direction TB

    class Competition {
        <<abstract Component>>
        +inference_rule() UnsupervisedCompetition
    }
    class UnsupervisedCompetition {
        <<abstract>>
        +forward(distances) CompetitionResult
    }
    class SupervisedCompetition {
        <<abstract>>
        +forward(distances, y, prototype_labels) SupervisedCompetitionResult
    }
    class WinnerTakesAll {
        +inference_rule() self
    }
    class Ranking {
        +inference_rule() self
    }
    class ClosestCorrectAndWrong {
        +inference_rule() WinnerTakesAll
    }

    class CompetitionResult {
        <<frozen dataclass>>
        +distances: Tensor
        +winners: Tensor
    }
    class RankedResult {
        <<frozen dataclass>>
        +ranks: Tensor
    }
    class SupervisedCompetitionResult {
        <<frozen dataclass>>
        +d_plus: Tensor
        +d_minus: Tensor
        +idx_plus: Tensor
        +idx_minus: Tensor
    }

    Competition <|-- UnsupervisedCompetition
    Competition <|-- SupervisedCompetition
    UnsupervisedCompetition <|-- WinnerTakesAll
    UnsupervisedCompetition <|-- Ranking
    SupervisedCompetition <|-- ClosestCorrectAndWrong

    ClosestCorrectAndWrong ..> WinnerTakesAll : inference_rule()

    CompetitionResult <|-- RankedResult
    WinnerTakesAll ..> CompetitionResult : produces
    Ranking ..> RankedResult : produces
    ClosestCorrectAndWrong ..> SupervisedCompetitionResult : produces
```

## 4. Training and History

`Trainer` administers and controls `VQModel` and `Strategy` for distributing the inference rule for training and inference itself. The inference rule inside `Strategy` is to monitor accuracy for test and validation datasets, while inference rule inside the model available as `predict` is for inference itself. This allows users to change the inference rule of the model after training it. The `Trainer` holds the strategy and the run settings (epochs, seed, early stopping) (ADR-0009).

The `Strategy` controls the learning procedure. The gradient based models are of the form `GradientStrategy` which holds the `Optimizer` such as SGD, and the `Loss` which was discussed in 2. The other path for heuristical models is `UpdateRuleStrategy` which computes a heuristic rule without using `Loss` (ADR-0008).

```mermaid
classDiagram
    direction TB

    class Strategy {
        <<abstract>>
        +inference_rule()* UnsupervisedCompetition
        +build_optimizer(model) Optimizer | None
        +step(run, x, y)* Tensor
        +config()* ComponentConfig
    }
    class GradientStrategy {
        +loss: Loss
        +optimizer_factory: Callable
        +build_optimizer(model) Optimizer
    }
    class UpdateRuleStrategy {
        +rule: UpdateRule
        +schedule: Schedule
    }
    class Loss {
        <<abstract>>
        +competition: Competition
        +inference_rule() UnsupervisedCompetition
    }
    class UpdateRule {
        <<abstract>>
        +update_(model, batch, lr) None
        +inference_rule() UnsupervisedCompetition
    }
    class VQModel {
        <<nn.Module>>
        -_set_inference_rule(rule, source) None
        -_record_training_run(details) None
    }
    class Run {
        <<frozen dataclass>>
        +model: VQModel
        +optimizer: Optimizer | None
    }

    Strategy <|-- GradientStrategy
    Strategy <|-- UpdateRuleStrategy
    GradientStrategy *-- Loss
    UpdateRuleStrategy *-- UpdateRule
    class Trainer {
        +strategy: Strategy
        +fit(model, data, epochs, seed) list~float~
    }
    class start_run {
        <<function>>
        +start_run(model, strategy, details) Run
    }

    Trainer o-- Strategy
    Trainer ..> start_run : calls once per fit()
    start_run ..> Strategy : inference_rule() + build_optimizer(model)
    start_run ..> VQModel : sets inference rule + TRAINING_RUN
    start_run ..> Run : returns
    Run o-- VQModel
    Strategy ..> Run : step(run, x, y)
```

A model is recording its `HistoryEvent`s to allow reproducibility in how a model was trained. We will detail the parts of `VQModel` related to the recording of `HistoryEvent`s here. `HistoryEvent`s are only recorded, if the `VQModel._history_enabled` flag is set to `True`. A record is triggered during each training and records `HistoryEvent` as a `list` of four types of information (ADR-0018)
- `kind`: `EventKind` explains which kind of event is triggered (ADR-0013)
    - `COMPONENT_SET` slot is set
    - `CONFIG_CHANGED` setting is changed
    - `INFERENCE_RULE_SET` inference rule is changed (either training or user/inference)
    - `TRAINING_RUN` details about the training run invoked
- `source`: `EventSource`
    - `USER` - configuration changes
    - `TRAINING` - training configuration
- `timestamp`: `datetime`
-`details`: `EventDetails` abstract frozen dataclass for possible events, instances are
    - `ComponentSet` - slot is changed or filled for the first time
    - `ConfigChanged` - if an object is `replace`d by new parameter settings
    - `InferenceRuleSet` - inference (`Competition`) rule is changed
    - `TrainingRun` - a training was started with its settings
with `ComponentConfig` being an attribute for configuration records  (ADR-0011)
```mermaid
classDiagram
    direction TB

    class VQModel {
        <<nn.Module>>
        +history: History
        -#95;#95;setattr#95;#95;(name, value) None
        -_set_inference_rule(rule, source) None
        -_record_training_run(details) None
    }
    class History {
        -_events: list~HistoryEvent~
        +enabled: bool
        +events: tuple~HistoryEvent~
        +record(kind, source, details) None
    }
    class HistoryEvent {
        <<frozen dataclass>>
        +kind: EventKind
        +source: EventSource
        +timestamp: datetime
        +details: EventDetails
    }
    class EventKind {
        <<enumeration>>
        COMPONENT_SET
        CONFIG_CHANGED
        INFERENCE_RULE_SET
        TRAINING_RUN
    }
    class EventSource {
        <<enumeration>>
        USER
        TRAINING
    }
    class Slot {
        <<enumeration>>
        PROTOTYPES
        DISTANCE
        READOUT
    }

    class EventDetails {
        <<abstract frozen dataclass>>
    }
    class ComponentSet {
        <<frozen dataclass>>
        +slot: Slot
        +component: ComponentConfig
    }
    class ConfigChanged {
        <<frozen dataclass>>
        +slot: Slot
        +changes: dict~str, tuple~
    }
    class InferenceRuleSet {
        <<frozen dataclass>>
        +rule: ComponentConfig
    }
    class TrainingRun {
        <<frozen dataclass>>
        +strategy: ComponentConfig
        +epochs: int | None
        +seed: int | None
    }
    class ComponentConfig {
        <<frozen dataclass>>
        +cls: type
        +schema: int
        +settings: dict
    }

    VQModel *-- History : owns, only the model writes
    History *-- "0..*" HistoryEvent : append-only
    HistoryEvent --> EventKind
    HistoryEvent --> EventSource
    HistoryEvent *-- EventDetails
    EventDetails <|-- ComponentSet
    EventDetails <|-- ConfigChanged
    EventDetails <|-- InferenceRuleSet
    EventDetails <|-- TrainingRun
    ComponentSet --> Slot
    ConfigChanged --> Slot
    ComponentSet --> ComponentConfig
    InferenceRuleSet --> ComponentConfig
    TrainingRun --> ComponentConfig
```
