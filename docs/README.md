# VeQ Architecture Design

Author: Thomas Davies
Date: 5-12-2026
Updated: 2026-12-30 (class diagrams show the code after the first iteration)

The architecture is derived from the ADR which can be conveniently read at https://lvlanson.github.io/VeQ/.

## 1. General Design
A `VQModel` will be a composition from different components (ADR-0006). Each component will be called a **slot** and the interaction between slots will be called a **contract** (ADR-0007). Any *Vector Quantizer* (VQ) can be composed from training and inference components (though they are related):
- Training & Inference:
  1. `Prototypes` - Set (`Tensor`) of prototypes
  2. `Distance` - Dissimilarity function, determining the dissimilarity between prototypes and data
- Exclusively Inference:
  1. `UnsupervisedCompetition` - Rule determining the vector quantization competition outcome
    - will be set by `start_run` and deep copied from the `Strategy` (ADR-0017)
  2. `ReadOut` - Associating labels with the competition outcome, i.e. prediction

All of the base components will be typed as *abstract base classes* (`ABC`). `ABC`s are allowed to inherit other `ABC`s, but concrete classes are only allowed to subclass an abstract class and never another concrete class (ADR-0013). Since some of the VQ models are heuristic and don't follow a stochastic gradient descent (SGD) approach, i.e. they don't expose a differentiable loss function, the Loss component will own the `Competition` (ADR-0016), while heuristic models will fallback to an `UpdateRuleStrategy` (planned) instead of the `Loss` (ADR-0008).

Further, the model is responsible to record the history (ADR-0018) of how it is configured and trained. Any changes will be recorded as `HistoryEvent`s in a `History`, where `HistoryEvent` will be further specified in 4.

```mermaid
classDiagram
    direction TB

    class VQModel {
        <<nn.Module>>
        +prototypes: Prototypes
        +distance: Distance
        +readout: ReadOut
        +inference_rule: UnsupervisedCompetition | None
        +history: History
        +forward(x) Tensor
        +predict(x) Tensor
        +set_inference_rule(rule) None
        -_set_inference_rule(rule, source) None
        -_record_training_run(details) None
    }

    class Prototypes {
        <<abstract Component>>
        +n_prototypes: int
        +dim: int
        +forward()* Tensor
    }
    class Distance {
        <<abstract Component>>
        +forward(x, w)* Tensor
    }
    class ReadOut {
        <<abstract Component>>
        +forward(result, prototype_labels)* Tensor
    }
    class UnsupervisedCompetition {
        <<abstract Component>>
        +forward(distances)* CompetitionResult
        +inference_rule() UnsupervisedCompetition
    }

    class LabeledPrototypes {
        +positions: nn.Parameter
        +labels: Tensor
    }
    class SquaredEuclideanDistance
    class EuclideanDistance
    class WinnerLabel
    class WinnerTakesAll

    VQModel *-- Prototypes
    VQModel *-- Distance
    VQModel *-- ReadOut
    VQModel *-- "0..1" UnsupervisedCompetition : inference_rule (deep copy)

    Prototypes <|-- LabeledPrototypes
    Distance <|-- SquaredEuclideanDistance
    Distance <|-- EuclideanDistance
    ReadOut <|-- WinnerLabel
    UnsupervisedCompetition <|-- WinnerTakesAll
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
        +settings: Mapping
        +schema: int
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
    class ReadOut {
        <<abstract>>
    }
    class UpdateRule {
        <<abstract>>
    }

    Component ..> ComponentConfig : config()
    Component <|-- Prototypes
    Component <|-- Distance
    Component <|-- Competition
    Component <|-- Loss
    Component <|-- ReadOut
    Component <|-- UpdateRule
```

## 2. Loss Architecture
The `Loss` exposes the optimization logic and the inference `Competition` logic to the model (handed over by `start_run`, ADR-0017). The `Loss` sits in the `Strategy` (ADR-0008, ADR-0016) and is built as
- `Loss` the main class
  - general loss contains `loss.competition: Competition`
  - loss is a generalization of `SupervisedLoss` and `UnsupervisedLoss`, but has no `forward` method to have explicit variants (supervised, unsupervised) (ADR-0016)
    - `SupervisedLoss.forward` takes labels `y` as input
    - `UnsupervisedLoss.forward` does not take labels `y` as input
    - `SemiSupervisedLoss` needs to be thought of at some later point
  - different classes can be derived from the general `Loss`
    - `GLVQLoss` for `SupervisedLoss` used in GLVQ
    - `NeuralGasLoss` (planned) for `UnsupervisedLoss` specifically for Neural Gas
  - LVQ1 has no loss, it is an `UpdateRule` (see 4., ADR-0008)

```mermaid
classDiagram
    direction TB

    class Loss {
        <<abstract Component>>
        +competition: Competition*
        +inference_rule()* UnsupervisedCompetition
    }
    class UnsupervisedLoss {
        <<abstract>>
        +forward(distances)* Tensor
    }
    class SupervisedLoss {
        <<abstract>>
        +forward(distances, y, prototype_labels)* Tensor
    }
    class GLVQLoss {
        +competition: Competition
        +forward(distances, y, prototype_labels) Tensor
        +inference_rule() WinnerTakesAll
    }

    class SupervisedCompetition {
        <<abstract>>
    }
    class ClosestCorrectAndWrong
    class WinnerTakesAll

    Loss <|-- UnsupervisedLoss
    Loss <|-- SupervisedLoss
    SupervisedLoss <|-- GLVQLoss

    GLVQLoss *-- SupervisedCompetition : owns
    SupervisedCompetition <|-- ClosestCorrectAndWrong : default of GLVQLoss
    GLVQLoss ..> WinnerTakesAll : inference_rule()
```

## 3. Competition Architecture
The `Competition` sits inside the `Loss` (ADR-0016) and produces a `CompetitionResult` which will be passed to the `ReadOut` later on. Since the loss would otherwise compute the competition a second time, the `Competition` lives inside the `Loss` (ADR-0016). The `Competition` logic can differ between `ReadOut` and `Loss`. Take for instance `GLVQ`, which during optimization uses the `ClosestCorrectAndWrong` logic, while during inference it simply computes the `WinnerTakesAll` rule. Therefore a `Competition` owns the `Competition.inference_rule()`. In the case that the `Competition` for optimization matches with the `Competition` for readout, the `Competition.inference_rule()` simply returns `self` (ADR-0017).
- `Competition` attribute of `Loss`
  - competition can be inherited by other abstract base classes such as `SupervisedCompetition` and `UnsupervisedCompetition`
  - possible `Competition`s for optimization can be `ClosestCorrectAndWrong` (GLVQ), `Ranking` (Neural Gas, planned)
  - possible `Competition`s which serve for optimization (heuristic) and `ReadOut` is `WinnerTakesAll`
- `Competition`s compute a `CompetitionResult`
  - the `CompetitionResult` is used for optimizing the models and where the `ReadOut` computes its prediction from
    - it holds the distance `Tensor` (ADR-0007) and the winner information of the competition
  - a `SupervisedCompetition` computes a `SupervisedCompetitionResult` instead, which holds the distances and indices of the closest correct and the closest wrong prototype. It is only used by the `Loss`, never by the `ReadOut` (ADR-0016)

```mermaid
classDiagram
    direction TB

    class Competition {
        <<abstract Component>>
    }
    class UnsupervisedCompetition {
        <<abstract>>
        +forward(distances)* CompetitionResult
        +inference_rule() UnsupervisedCompetition
    }
    class SupervisedCompetition {
        <<abstract>>
        +forward(distances, y, prototype_labels)* SupervisedCompetitionResult
        +inference_rule()* UnsupervisedCompetition
    }
    class WinnerTakesAll {
        +forward(distances) CompetitionResult
    }
    class ClosestCorrectAndWrong {
        +forward(distances, y, prototype_labels) SupervisedCompetitionResult
        +inference_rule() WinnerTakesAll
    }

    class CompetitionResult {
        <<frozen dataclass>>
        +distances: Tensor
        +winners: Tensor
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
    SupervisedCompetition <|-- ClosestCorrectAndWrong

    ClosestCorrectAndWrong ..> WinnerTakesAll : inference_rule()
    WinnerTakesAll ..> CompetitionResult : produces
    ClosestCorrectAndWrong ..> SupervisedCompetitionResult : produces
```

## 4. Training and History

`Trainer` administers and controls `VQModel` and `Strategy` for distributing the inference rule for training and inference itself. The inference rule inside `Strategy` is to monitor accuracy for test and validation datasets, while inference rule inside the model available as `predict` is for inference itself. This allows users to change the inference rule of the model after training it. The `Trainer` holds the strategy, the number of epochs is passed to `Trainer.fit` (ADR-0009). Early stopping is planned. VeQ never sets the seed, it only records it (see `HistoryEvent` below, ADR-0018). `Trainer.fit` calls `start_run` once, which hands the inference rule to the model and returns a `Run`. The `Run` holds everything that belongs to a single training, i.e. the model, the optimizer and the epochs, such that the `Strategy` stays stateless (ADR-0019).

The `Strategy` controls the learning procedure. The gradient based models are of the form `GradientStrategy` which holds the class and the settings of the `Optimizer` such as SGD, and the `Loss` which was discussed in 2. The `Optimizer` itself is built for each run by `build_optimizer(model)`. `GradientStrategy` is abstract, `SupervisedGradientStrategy` is the variant for labeled data. The `Trainer` only calls `step_batch(run, batch)`, which unpacks the batch and calls `step`, so the same `Trainer` works for every kind of learning. Own training loops call `step(run, x, y)` directly.

```mermaid
classDiagram
    direction TB

    class Trainer~BatchT~ {
        +strategy: Strategy
        +fit(model, data, epochs) list~float~
    }
    class start_run {
        <<function>>
        +start_run(model, strategy, epochs, overwrite_inference_rule) Run
    }
    class Run {
        <<frozen dataclass>>
        +model: VQModel
        +optimizer: Optimizer | None
        +epochs: int | None
        +iter_epochs() Iterator~int~
    }
    class VQModel {
        <<nn.Module>>
        -_set_inference_rule(rule, source) None
        -_record_training_run(details) None
    }

    class Strategy~BatchT~ {
        <<abstract>>
        +inference_rule()* UnsupervisedCompetition
        +config()* ComponentConfig
        +step_batch(run, batch)* Tensor
        +build_optimizer(model) Optimizer | None
    }
    class GradientStrategy["GradientStrategy#lt;BatchT, LossT#gt;"] {
        <<abstract>>
        +loss: LossT
        -_optimizer_cls: type~Optimizer~
        -_optimizer_settings: dict
        +inference_rule() UnsupervisedCompetition
        +config() ComponentConfig
        +build_optimizer(model) Optimizer | None
    }
    class SupervisedGradientStrategy {
        +step(run, x, y) Tensor
        +step_batch(run, batch) Tensor
    }
    class SupervisedLoss {
        <<abstract>>
    }

    Strategy <|-- GradientStrategy
    GradientStrategy <|-- SupervisedGradientStrategy
    SupervisedGradientStrategy *-- SupervisedLoss : loss

    Trainer o-- Strategy
    Trainer ..> start_run : calls once per fit()
    Trainer ..> Strategy : step_batch(run, batch) per batch
    start_run ..> Strategy : inference_rule(), config(), build_optimizer(model)
    start_run ..> VQModel : sets inference rule, records TrainingRun
    start_run ..> Run : returns
    Run o-- VQModel
```

The other path for heuristical models is an `UpdateRule` which computes a heuristic rule without using `Loss` (ADR-0008). It returns the movement of the prototypes and does not change them itself. The `UpdateRuleStrategy` which will apply this movement during training is planned.

```mermaid
classDiagram
    direction TB

    class UpdateRule {
        <<abstract Component>>
        +inference_rule()* UnsupervisedCompetition
    }
    class SupervisedUpdateRule {
        <<abstract>>
        +forward(x, positions, distances, y, prototype_labels)* Tensor
    }
    class LVQ1Rule {
        +forward(x, positions, distances, y, prototype_labels) Tensor
        +inference_rule() WinnerTakesAll
    }
    class WinnerTakesAll

    UpdateRule <|-- SupervisedUpdateRule
    SupervisedUpdateRule <|-- LVQ1Rule
    LVQ1Rule *-- WinnerTakesAll : owns
```

A model is recording its `HistoryEvent`s to allow reproducibility in how a model was trained. We will detail the parts of `VQModel` related to the recording of `HistoryEvent`s here. `HistoryEvent`s are only recorded, if the `History.enabled` flag is set to `True`, which is the default and can be turned off with `VQModel(..., record_history=False)`. A record is triggered whenever a slot is set or changed, the inference rule is set or a training is started. Each `HistoryEvent` holds four types of information (ADR-0018)
- `source`: `EventSource`
    - `USER` - configuration changes
    - `TRAINING` - training configuration
- `timestamp`: `datetime`
- `seed`: the seed PyTorch holds at the time of recording
- `details`: `EventDetails` is one of four frozen dataclasses, its type tells which kind of event was triggered
    - `ComponentSet` - slot is changed or filled for the first time
    - `ConfigChanged` - if an object is `replace`d by new parameter settings (ADR-0020)
    - `InferenceRuleSet` - inference (`Competition`) rule is changed (either training or user/inference)
    - `TrainingRun` - a training was started with its settings
with `ComponentConfig` being an attribute for configuration records (ADR-0011)

```mermaid
classDiagram
    direction TB

    class VQModel {
        <<nn.Module>>
        +history: History
        +set_inference_rule(rule) None
        -#95;#95;setattr#95;#95;(name, value) None
        -_set_inference_rule(rule, source) None
        -_record_training_run(details) None
    }
    class History {
        +enabled: bool
        +events: tuple~HistoryEvent~
        +record(source, details) None
    }
    class HistoryEvent {
        <<frozen dataclass>>
        +source: EventSource
        +timestamp: datetime
        +details: EventDetails
        +seed: int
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
        <<type alias>>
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
    }
    class ComponentConfig {
        <<frozen dataclass>>
        +cls: type
        +settings: Mapping
        +schema: int
    }

    VQModel *-- History : owns, only the model writes
    History *-- "0..*" HistoryEvent : append-only
    HistoryEvent --> EventSource
    HistoryEvent *-- EventDetails
    EventDetails .. ComponentSet : one of
    EventDetails .. ConfigChanged : one of
    EventDetails .. InferenceRuleSet : one of
    EventDetails .. TrainingRun : one of
    ComponentSet --> Slot
    ConfigChanged --> Slot
    ComponentSet --> ComponentConfig
    InferenceRuleSet --> ComponentConfig
    TrainingRun --> ComponentConfig
```
