# 0007. File-based run folders

Status: accepted

## Context
Results were scattered across outputs/, results/, runs/ with duplicates.

## Options considered
MLflow or Weights & Biases (extra services, accounts, Colab egress).

## Decision
runs/<timestamp>-<name>/ holding config, metrics, predictions, env info, git SHA and log. Git-ignored; curated numbers go to reference/.

## Consequences
Works offline and on Colab; downloaded run folders are self-describing.
