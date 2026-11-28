# ADR-0001: Record architecture decisions

- Status: accepted
- Date: 2026-11-28
- Deciders: Thomas Davies

## Context
VeQ is a long-lived research library with several future contributors.
Design decisions (Rust core, autograd strategy, serialization …) must stay
traceable after the people who made them have moved on.

## Decision
We record every significant design decision as a short Markdown ADR in
`docs/adr/`, numbered sequentially (`NNNN-title.md`), using this template:
Context → Decision → Consequences. ADRs are immutable once accepted;
a changed decision gets a new ADR that supersedes the old one.

## Consequences
- Design rationale lives next to the code and is versioned with it.
- Sphinx renders the ADRs as part of the documentation.
- Small overhead per decision; PRs that change the design must add an ADR.
