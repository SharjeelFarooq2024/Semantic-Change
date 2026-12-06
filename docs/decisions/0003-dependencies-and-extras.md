# 0003. Small core, optional extras

Status: accepted

## Context
The old requirements mixed UI, plotting, retrieval and training libraries.

## Options considered
One flat requirements file; everything in core.

## Decision
Core: numpy, pandas, scipy, scikit-learn, torch, transformers, pydantic, typer. Extras: retrieval, ui, notebooks, train, dev.

## Consequences
A plain install stays light; heavy or optional tooling is opt-in.
