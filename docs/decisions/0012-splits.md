# 0012. Deterministic, leakage-tested splits

Status: accepted

## Context
Near-duplicate contexts leak across folds and inflate scores.

## Options considered
Plain stratified KFold.

## Decision
Near-duplicate groups (token-set Jaccard >= 0.80) + StratifiedGroupKFold stratified by word x label; 5 outer / 3 inner folds, inner seed = seed + 10*outer_fold. LOLO and LOPO as additional protocols.

## Consequences
Matches the reference protocol so parity can be shown; leakage is asserted in tests.
