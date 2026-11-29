# ADR-0014: Every component carries its literature references

- Status: Accepted
- Date: 2026-11-29
- Deciders: Thomas Davies
- Author: Claude

## Context
VQ methods are defined in papers, and users must be able to find where a method was introduced and where it was used. A per-method literature backlog also helps the group's own research.

## Decision
- Each component and preset declares `references` with an `introduced` and a `used_in` list of BibTeX keys into one central `docs/references.bib`. `used_in` is non-exhaustive.
- Sphinx renders them on each class page (`sphinxcontrib-bibtex`).
- CI fails if a component has no `introduced` entry. If no seminal paper exists, it must say so explicitly: `introduced=Reference.unavailable(reason="...")`.
- `model.cite()` returns BibTeX for exactly the components in a model.

## Consequences
- (+) Every method traceable to its origin
- (+) Literature backlog grows with the library
- (+) Users get citations for their methods sections
- (-) Contributors must maintain references.bib

## Alternatives
- References only in docstrings: unstructured, not checkable by CI.
- No enforcement: references would go missing over time.
