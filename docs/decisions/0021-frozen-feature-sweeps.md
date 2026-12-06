# 0021. Layer and SVM sweeps on the frozen features: no confirmed improvement

Status: accepted (result recorded; reference system unchanged)

## Context
Before spending GPU time on fine-tuning, the cheap levers on the frozen encoder were swept: which
hidden layers to pool (all 12 single layers and 9 groups) and the SVM settings (C, kernel degree,
RBF). All variants use the same grouped nested CV; 3 seeds for the sweep, then 3 fresh seeds
(7, 13, 99) for the leaders. Intervals are paired bootstraps over the ten words.

## Results (official F1, mean over seeds; reference = layers 9-12 + 5-8, C=1, poly degree 2)
| Variant | Seeds 42/100/2026 | Seeds 7/13/99 (unseen) |
|---|---|---|
| reference | 0.7457 | 0.7443 |
| last two layers (11-12) | 0.7587 (+0.013, CI [-0.004, 0.031]) | 0.7562 (+0.012, CI [-0.007, 0.038]) |
| layers 6-9 plus 12 | 0.7590 (+0.013, CI [0.000, 0.028]) | 0.7582 (+0.014, CI [0.002, 0.029]) |
| any single layer 1-10 | 0.61-0.74 (all below reference) | n/a |
| SVM C in {0.1, 0.3, 3, 10}, degree 1 or 3 | 0.731-0.745 (none above reference) | n/a |
| SVM RBF kernel | 0.61-0.70 (clearly worse) | n/a |

## Decision
Keep the reference recipe as the headline system. The two leading layer groups are +1.2 to +1.4
points on both seed sets, the same direction each time, but 21 layer variants were compared on
ten words, the intervals include zero or touch it, and the second sweep re-checks winners picked
on the same data (it removes split luck, not dataset-level selection). They are reported as a
suggestive trend, not as an adopted improvement. SVM hyper-parameters are on a plateau around the
reference setting.

## Consequences
Differences below roughly two points are not reliable with this data size. Larger gains have to
come from a different kind of change (fine-tuned or definition-aware models), which is the next
experiment. Tables: `reference/results/sweep_*.csv`.
