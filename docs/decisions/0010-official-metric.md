# 0010. One in-house metric implementation validated against the vendored official evaluator

Status: accepted

## Context
Three divergent F1 implementations existed.

## Options considered
Call the official script only (slow, awkward for CV); copy-paste variants.

## Decision
semchange.eval implements the metrics vectorised; tests compare it with the vendored official evaluator (ChangeIsKey/semeval2027-task3, commit 0e69238) on random and degenerate inputs.

## Consequences
Fast CV loops with a verified link to the official definition.

## Addendum: Subtask 1 gold is multi-sense
262 of 1,983 gold usages (244 with two senses, 18 with three) carry several sense ids. B-cubed
therefore compares *sets* of clusters, and sense distributions for Subtask 1b use fractional
counts (a usage with k senses contributes 1/k to each), exactly as the official loader does.
Predictions from clustering are single-cluster sets.
