# ADR-0017: Inference determination from training

- Status: Accepted
- Date: 2026-12-3
- Deciders: Thomas Davies
- Related: [ADR-0016](/docs/adr/0016-competition-in-loss.md), [ADR-0011](/docs/adr/0011-file-format-saving.md)
---
- Amended: 2026-12-9
    - Decision 1 added
    - Old (2) removed
    - (4) inference taken from loss removed
    - (5) training override removes
- Author: Thomas Davies

## Context
A model needs an inference rule for usage after training. Conventional neural networks have a pretty straight forward inference of what the model was trained on will directly determine the inference rule. VQ may differ in this regard, i.e., GLVQ is trained on the best matching prototypes of correct/incorrect classes, where the loss is determined from, while inference still is determined by the winner takes all rule. Since the winner takes all rule will also be held in the loss, it is crucial to decide whether to put it in two places and if they are in reference or by copy put there.

A supervised rule such as `ClosestCorrectAndWrong` needs the labels `y`, which are not available at prediction time, so it cannot be used for inference directly.

## Decision
1. The inference rule comes from `strategy.inference_rule()`
- ~The inference rule will be derived from the loss slot and saved in `self._inference_rule`~ (removed 9-12-2026)
2. The inference rule will be deep copied by `start_run(model, strategy)` (ADR-0019)
3. Every competition declares `inference_rule()`: an `UnsupervisedCompetition` returns itself, a `SupervisedCompetition` returns its unsupervised counterpart (e.g. `ClosestCorrectAndWrong` → `WinnerTakesAll`). The model never checks the type.
4. ~The inference rule is taken from the loss when the loss is assigned or training starts, never inside `forward`.~ The rule last used in training is the default.
5. The user can override it with `model.set_inference_rule(rule)`. ~Training again overwrites the override.~ Deepcopying overwrites at training automatically.
6. The inference rule is saved with the model [(ADR-0011)](/docs/adr/0011-file-format-saving.md).
7. Training and prediction are explicit paths: the Strategy calls the loss, `model.predict()` uses the inference rule. There is no branching on PyTorch's `self.training` flag.

## Consequences
- (+) no confusion when using references
- (+) loss contains all decision logic, no matter if its inference competition or training competition
- (+) restored models predict exactly as before saving
- (-) nesting might make it not intuitive to set the inference rule into loss function
- (-) a user override is silently replaced by retraining (to be made visible by the model history, ADR-0018)

## Alternatives
- passing by reference:
    - saving a model can lead to confusion about different states of loss and inference
    - changing one rule, will change the other
- only `SupervisedCompetition` declares `inference_rule()`: the model needs an `isinstance` check for every new kind of rule
