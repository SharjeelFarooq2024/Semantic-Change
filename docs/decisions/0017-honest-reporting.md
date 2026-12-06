# 0017. Report mean +- SD over >=3 seeds; label dev-CV and oracles

Status: accepted

## Context
The headline 76.33% is a single seed; the 3-seed mean is 74.60 +- 1.49. One earlier method chose k from gold labels.

## Options considered
Report the best seed.

## Decision
All claims use the same protocol, >=3 seeds and paired bootstrap against the baseline. Gold-informed variants are labelled oracles.

## Consequences
Claims stay defensible under review.
