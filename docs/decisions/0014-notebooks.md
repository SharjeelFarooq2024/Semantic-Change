# 0014. Jupytext-paired notebooks that only call the package

Status: accepted

## Context
EDA lived inside src/ as scripts; there were no notebooks.

## Options considered
Plain .ipynb with logic inside.

## Decision
notebooks/*.py (percent format) paired with .ipynb; outputs stripped by nbstripout; smoke-run with nbmake. Notebooks use %autoreload and import from semchange.

## Consequences
Diffable, testable, and the shared logic stays in the package.
