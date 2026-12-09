# ADR-0016: Loss owns the competition rule

- Status: Accepted, supersedes ADR-0007 (in part)
- Date: 2026-12-3
- Author: Thomas Davies
---
- Amended: 2026-12-9  (Decision 3-6)
- Author: Thomas Davies

## Context
In early ADRs we decided the competition to be its own slot in the pipeline of determining the result as some `CompetitionResult` object. Since at this point in the pipeline no label information is available, no useful information can be processed in computing the loss. A `CompetitionResult` therefore can hold the prototype of the `WinnerTakesAll`  competition and the distance matrix. Since the distance matrix was one of the (in this case the only) parameter passed to the competition, no useful value is determined for the loss function, which ultimately will result in redundant computation, since the loss function needs to compute similar, if not the same, computation again.

For example, GLVQ needs the closest correct and closest wrong prototype (d⁺, d⁻), which requires the labels `y`, so the winner computed beforehand is never used.

## Decision
1. The competition will not be a slot in the training pipeline (remains a slot in the loss)
    - we will save compute by omitting redundant computations
    - `Competition` remains an abstract base class and stays swappable; only the separate training step is removed
2. The competition will move to the loss
    - since the loss and the competition rule are conceptionally connected, the loss seems to be the best fit for placing it inside the loss
    - heuristic models can directly access the competition rule
3. `Loss` will be an abstract class only holding the `Competition`. The `Loss` will branch into two abstract subclasses
    - `UnsupervisedLoss` not dependent on label information in the forward computation
    - `SupervisedLoss` dependent on label information in the forward computation
4. The `Loss` will live inside the `GradientStrategy`. `GradientStrategy` is a subclass of `Strategy` [(ADR-0008)](/docs/adr/0008-separation-gradient-and-training.md) (opposed to `UpdateRuleStrategy`, which uses heuristic update rules)
5. There are two kinds of competition: `Competition`
    - `UnsupervisedCompetition`, e.g. `WinnerTakesAll`, `Ranking`
    - `SupervisedCompetition`, e.g. `ClosestCorrectAndWrong`
    each with its own result dataclass.
6. ~The loss is its own slot; the `Strategy` only drives the optimisation (ADR-0008).~ (see 4)
7. Which rule is used for prediction is decided in ADR-0017.

## Consequences
- (+) pipeline compacter and omits redundant computation
- (+) training pipeline clearer
- (+) a native kernel can fuse distance and competition inside the loss
- (-) competition is a little hidden
- (-) initialization a little more complicated

## Alternatives
- keep the competition as a separate step before the loss: wasted computation (e.g. an unused `argmin` for GLVQ)
- a training/inference flag on the model: hidden branching in `forward`, easy to get wrong
