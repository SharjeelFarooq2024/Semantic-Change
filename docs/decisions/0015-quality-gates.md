# 0015. ruff, mypy, pytest markers, pre-commit

Status: accepted

## Context
No linting or consistent test layout; three test roots.

## Options considered
None.

## Decision
ruff lint+format, mypy, pytest with markers slow/gpu/network, pre-commit, and an inert CI workflow (no remote).

## Consequences
Fast default test tier; slow parity runs are opt-in.
