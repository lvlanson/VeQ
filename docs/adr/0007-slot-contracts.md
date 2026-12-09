# ADR-0007: Shared cores and slot contracts

- Status: Superseded in part (CompetitionResult) by [ADR-0016](0016-competition-in-loss.md)
- Date: 2026-11-29
- Deciders: Thomas Davies

## Context
Distance functions are mathematically speaking of the form $d(x, y)$ with the requirements given by the definition of a dissimilarity, not necessarily a metric. Hence, any distance function for vector quantization will be of the form `d(x, W)` where `W` reflects the "prototypes". Prototypes can look vastly different depending on which scheme is chosen. In GMLVQ prototypes can each have their own $\Omega$ matrix or can be located in the latent space, which is the projection space of the $\Omega$ matrix which can be different from the data space. Further, relational LVQ variants compose prototypes from datapoints from a set of weights $\alpha_i$. Thus, an architecture has to be agreed on, how to realize the different instantiatons of distance functions, such that they embed nicely into a composition design of models.

Further, different VQ models will offer different kind of results from the competition computation. Neural gas will give the different ranks for each prototype, (G(M))LVQ will give the best matching prototypes for data points. Hence, it is required to find a uniform approach, such that any of the vector quantized models can deal with the variety of outcomes. From now on we will call such an abstract concept where VQ models act differently a *slot* and refer to the relation between two layers of a composition/slots as *contract*

## Decision
A slot will be an interface, and a model will require such interfaced functions to be accepted in their slots. For instance, any distance function will take a data tensor `X` and a prototype object `P` as input, where the prototype will determine how the distance function can act on it. Distance functions can hold flags, such that they can signal further requirements or special computations based on their fabric. Distance functions will uniformly return a dissimilarity matrix $(n \times k)$ with $k$ prototypes. The results of a competition, `CompetitionResult`, will be interfaced such that a loss can compute on it properly. Different loss functions require different types of `CompetitionResults`, thus they will be distinguished by flags. Some models require a post-step hook `.project_()` for stability concerns such as that $trace(\Omega^T\Omega) = 1$ for GMLVQ or $\sum \alpha_i = 1$ for relational LVQ.

## Consequences
- (+) clear requirements for slots
- (+) high interoperability for contracts with clear requirements
- (+) handling of "exotic" distance functions enabled
- (+) contracts have a clear blueprint for implementation
- (-) complex implementations for contracts
- (-) high level requirement of implementing own complex contracts

## Alternatives
- Hardcoded Paths: Less flexible and more code required, since "exotic" distance functions would all require their own composition components, which only differ in how they accept the results of the distance computation
- Each loss or rule computes its own winner: duplicated logic, inconsistent results
