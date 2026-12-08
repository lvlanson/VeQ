# ADR-0016: Loss owns the competition rule

- Status: Accepted
- Date: 3-12-2026
- Author: Thomas Davies

## Context
In early ADRs we decided the competition to be its own slot in the pipeline of determining the result as some `CompetitionResult` object. Since at this point in the pipeline no class information is available, no useful information can be processed in computing the loss. A `CompetitionResult` therefore can hold the prototype of the `WinnerTakesAll`  competition and the distance matrix. Since the distance matrix was one of the (in this case the only) parameter passed to the competition, no useful value is determined  for the loss function, which ultimately will result in redundant computation, since the loss function needs to compute similar, if not the same, computation again.

For example, GLVQ needs the closest correct and closest wrong prototype (d⁺, d⁻), which requires the labels `y`, so the winner computed beforehand is never used.

## Decision
1. The competition will not be a slot in the training pipeline (remains a slot in the loss)
    - we will save compute by omitting redundant computations
    - `Competition` remains an abstract base class and stays swappable; only the separate training step is removed
2. The competition will move to the loss
    - since the loss and the competition rule are conceptionally connected, the loss seems to be the best fit for placing it inside the loss
    - heuristic models can directly access the competition rule
3. The loss takes the distances: `loss(distances)`. `SupervisedLoss(Loss)` additionally requires `y` and the prototype labels.
4. There are two kinds of competition: `Competition` (unsupervised, e.g. `WinnerTakesAll`, `Ranking`) and `SupervisedCompetition` (e.g. `ClosestCorrectAndWrong`), each with its own result dataclass.
5. The loss is its own slot; the `Strategy` only drives the optimisation (ADR-0008).
6. Which rule is used for prediction is decided in ADR-0017.

## Consequences
- (+) pipeline compacter and omits redundant computation
- (+) training pipeline clearer
- (+) a native kernel can fuse distance and competition inside the loss
- (-) competition is a little hidden
- (-) initialization a little more complicated

## Alternatives
- keep the competition as a separate step before the loss: wasted computation (e.g. an unused `argmin` for GLVQ)
- a training/inference flag on the model: hidden branching in `forward`, easy to get wrong
