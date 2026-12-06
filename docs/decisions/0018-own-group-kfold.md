# 0018. Ship our own stratified group k-fold

Status: accepted

## Context
The reference fold assignment (seed 42) and every threshold calibrated on inner folds depend on
scikit-learn's `StratifiedGroupKFold`. Version 1.7.2 (used for the reference results) and
1.9.1 (current) produce different folds for the same seed: newer releases fixed how
`shuffle=True` permutes groups. With the library splitter our seed-42 folds did not match
`reference/legacy/subtask2/splits_seed42.csv`.

## Options considered
- Pin scikit-learn==1.7.2: breaks on newer Pythons/wheels and silently changes splits for
  anyone who installs a newer release.
- Commit the fold tables and never recompute: inner folds are recomputed inside every run, so
  calibration would still drift.
- Keep the algorithm in-tree (chosen).

## Decision
`semchange.data.grouped_kfold.stratified_group_folds` re-implements the 1.7.2 algorithm
(BSD-3 licensed source, attributed in the module docstring), including its shuffle quirk. All
outer, inner and multi-seed splits use it.

## Consequences
Splits are identical across scikit-learn versions and match the reference protocol, so parity
with the reported 76.33% is attainable. A unit test pins seed-42 folds to the legacy file. The
shuffle quirk is documented in the module; folds remain leakage-free and stratified.
