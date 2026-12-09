# ADR-0018:  Models' ability to save history

- Status: Accepted
- Date: 3-12-2026
- Deciders: Thomas Davies
- Related: [ADR-0011](/docs/adr/0011-file-format-saving.md), [ADR-0014](/docs/adr/0014-literature-references.md), [ADR-0017](/docs/adr/0017-inference-rule.md)
---
- Amended: 9-12-2026 (Decision 5)
- Author: Thomas Davies

## Context
Whether in development or research reproducibility is crucial for solid development of machine learning models. Since the library is designed to enable high flexibility with low effort of achieving it, it is desirable to record how a model is setup and how it was trained.

## Decision
History will be recorded throughout the models lifetime. First, when initializing the model all set parameters will be recorded. Anytime a parameter is changed (except for model weights) the change will be recorded in the model's history. The history feature can be turned off
1. "Parameters" here means the configuration: chosen components, their settings and the inference rule, not the trainable weights (`nn.Parameter`).
2. `model.history` is an append-only list of frozen dataclasses with a typed `EventKind` (ADR-0013), e.g. `COMPONENT_SET`, `CONFIG_CHANGED`, `INFERENCE_RULE_SET`, `TRAINING_RUN`, each with its source (`USER` or `TRAINING`) and a timestamp.
3. Only changes are recorded. A training run is one event (strategy, epochs, seed), never one per step. Values produced by a schedule are not recorded, only the schedule itself.
4. History is on by default. The history is saved with the model (ADR-0011); if it was turned off, the saved file says so.
5. `EventDetails` (abstract frozen dataclass) will be stored in `details` and is a typed object, e.g.
    - `ComponentSet`, `ConfigChanged`, `InferenceRuleSet`, `TrainingRun`
    where some contain a `ComponentConfig`

## Consequences
- (+) High transparency in model's training
- (+) High ability of reproducibility
- (+) A user override replaced by retraining (ADR-0017) becomes visible
- (-) Possibly lots of information will be saved

## Alternatives
- logging persistent or live:  might be confusing or verbose
- no history: bad for reproducibility
- Python `logging`: lost when the process ends and not stored with the model
