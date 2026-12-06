# 0025. Pre-registered fusion of heterogeneous systems

Status: accepted; result recorded below (rule written and committed BEFORE the fine-tune results for seeds 100 and 2026 were seen)

## Question
Do the per-word SVM and the multi-task fine-tuned model make sufficiently different mistakes that a
simple vote beats the reference system?

## Rule (fixed now; no tuning allowed afterwards)
* Systems: (1) reference per-word SVM, (2) `ens_ref_last2_split` ensemble, (3) multi-task fine-tune.
* Fusion: per-usage **majority vote** of the three systems' final binary predictions. Each system is
  already calibrated inside its own nested folds, so the vote adds no fitted parameter and no leakage.
* Seeds: 42, 100, 2026 (same outer folds for every system).
* Metric: official F1 per seed, and per-word F1 averaged over seeds for the test.
* Test: exact two-sided sign-flip test over the ten words against the reference.
* Multiple comparisons: Holm over **five** comparisons with the reference made in this phase
  (three ensembles, the fine-tune, and this fusion), even though only some are adoption candidates.
* Adoption bar: Holm-adjusted p < 0.05 and a bootstrap interval excluding zero. Otherwise the
  reference stays the headline and the result is reported as exploratory.

## Not allowed afterwards
Changing the member systems, the vote rule, the seeds or the family size after seeing results.

## Result (seeds 42/100/2026, executed once, exactly as pre-registered)
| System | Mean F1 | Diff vs reference | 95% CI | Sign-flip p | Holm p (5 tests) | Words improved |
|---|---|---|---|---|---|---|
| ens_ref_last2_split | 0.7567 | +0.0110 | [+0.0014, +0.0204] | 0.0625 | 0.3125 | 7/10 |
| finetune_multitask | 0.7541 | +0.0084 | [-0.0338, +0.0562] | 0.7363 | 1.0000 | 6/10 |
| vote_svm_ens_ft | 0.7537 | +0.0080 | [-0.0002, +0.0159] | 0.0977 | 0.3906 | 7/10 |

Reference over the same seeds: 0.7457 +- 0.0153. Fine-tune by seed: 0.7550 / 0.7550 / 0.7523 (SD 0.0016).

## Decision
The adoption bar (Holm p < 0.05 with an interval excluding zero) is not met by any candidate, so the
reference system remains the headline. The vote does not beat its best member, and the fine-tune's
mean is statistically indistinguishable from the reference. The fine-tune's very low seed-to-seed SD
(0.0016 vs 0.0153) is a real, separately reportable property: it is a more stable system, not a more
accurate one. Per word the fine-tune is much better on some (exportera +0.21, dumpa +0.05) and much
worse on others (froken -0.30), which explains why averaging helps little.

## Consequences
No improvement in accuracy is claimed. Tables: `reference/results/fusion_preregistered_adr0025.csv`
and `finetune_multitask_seeds_42_100_2026.csv`.
