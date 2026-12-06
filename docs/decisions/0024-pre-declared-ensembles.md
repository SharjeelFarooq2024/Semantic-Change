# 0024. Score-averaging ensembles: small consistent gain, not adopted as the headline

Status: accepted (reported as an optional exploratory variant)

## Context
After ADR 0021 (layer sweeps, no confirmed gain) the remaining low-risk way to raise the
in-vocabulary Subtask 2 score was variance reduction: average the per-word SVM scores obtained
from different layer views. To keep the comparison honest the rules were fixed **before** running:
exactly three ensembles, no tuning loop, evaluation on seeds 42/100/2026 and on unseen seeds
7/13/99, adoption only if the gain survives Holm correction over the three comparisons.

## Ensembles (declared in `pipelines/sweep.py`)
* `ens_ref_last2`: reference view + layers 11-12.
* `ens_ref_last2_split`: the above + layers 6-9 with layer 12.
* `ens_four_views`: the above + layer 11 alone.

## Results (official F1; reference 0.7450 over six seeds)
| Ensemble | Mean | Diff | Bootstrap 95% CI | Sign-flip p | Holm p |
|---|---|---|---|---|---|
| ens_ref_last2 | 0.7499 | +0.0050 | [-0.0023, +0.0129] | 0.268 | 0.268 |
| ens_ref_last2_split | 0.7575 | +0.0125 | [+0.0029, +0.0251] | 0.027 | 0.076 |
| ens_four_views | 0.7559 | +0.0109 | [+0.0033, +0.0192] | 0.025 | 0.076 |

For `ens_ref_last2_split`, 8 of 10 words improve (largest: `fröken` +0.062; `motiv` -0.008 and `skär` -0.005
decrease). The gain has the same sign on both seed sets (+0.011 and +0.014).

## Decision
The adoption rule is not met (Holm p = 0.076 > 0.05), so the reference system stays the headline.
The best ensemble is reported as a modest, consistent, but statistically unconfirmed improvement of
about 1.2 points. Caveats: the candidate views were suggested by the earlier layer sweep (same
data), ten words give little power, and the fresh seeds remove split luck but not dataset-level
selection. Tables: `reference/results/sweep_ensembles_*.csv`, `ensembles_pooled_six_seeds.csv`.

## Consequences
Anyone quoting the ensemble must quote it as exploratory. Reproduce with
`semchange sweep ensembles`. A hidden-test run is the only way to confirm it.
