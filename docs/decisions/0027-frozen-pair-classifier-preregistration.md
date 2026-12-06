# 0027. Pre-registration: English-trained frozen-feature definition matcher, tested zero-shot on Swedish

Status: proposed (written and committed BEFORE any run of this system on the Swedish data)

## Question
Does a word-agnostic classifier trained on English (usage, definition) pairs, using frozen XLM-R features,
transfer to Swedish words and definitions it has never seen?

## Fixed design (no changes after seeing Swedish results)
* Data: same pinned English sources and pair construction as ADR 0026 (positive = own sense definition,
  negative = another sense of the same lemma; 10% of lemmas held out for English validation).
* Size: 20,000 training usages (40,000 pairs), 2,000 validation usages (4,000 pairs). Seeds 42, 100, 2026
  (they change the sampled pairs and the held-out lemmas).
* Features: usage = target sub-word mean over layers 9-12 and 5-8, L2-normalised (the reference recipe);
  definition = the same recipe over all definition tokens; pair vector = [u, d, u*d, |u-d|].
* Classifier: StandardScaler + logistic regression, C = 0.01, class-balanced. C is NOT tuned.
* Test: the 1,983 Swedish dev usages scored against their word's Swedish definition, zero-shot.
* Threshold: chosen on English validation only (maximising macro-F1); also report 0.5.

## Metrics and rules
* Sanity (English validation AUC): must be >= 0.65 or the Swedish result is uninterpretable.
* Primary: mean within-word AUC over the ten Swedish words, averaged over the three seeds.
* Success: mean within-word AUC >= 0.60 and the bootstrap 95% interval (over words) has a lower bound > 0.5.
  Anything weaker is reported as not established.
* Secondary: pooled AUC; official F1 at the English threshold and at 0.5; the global prior is 0.361.
* Honest framing: a pass would show that English definition matching transfers to ten Swedish words; it would
  not establish performance on other words or languages.

## Not allowed afterwards
Changing sample sizes, C, features, seeds, metrics or the success bar after seeing Swedish results.

## Result (seeds 42/100/2026, run once as pre-registered)
Sanity passed: English validation AUC 0.723 / 0.722 / 0.720.

| Seed | Swedish mean within-word AUC | 95% CI (over words) | Pooled AUC | Official F1 at English threshold | at 0.5 |
|---|---|---|---|---|---|
| 42 | 0.571 | [0.504, 0.639] | 0.718 | 0.404 | 0.394 |
| 100 | 0.578 | [0.494, 0.664] | 0.572 | 0.390 | 0.376 |
| 2026 | 0.572 | [0.496, 0.647] | 0.568 | 0.389 | 0.385 |
| mean | **0.574** | [0.508, 0.644] | | 0.394 | 0.385 |

Per word (mean of seeds): herre 0.77, suga 0.75, fröken 0.63, kvinna 0.60, motiv 0.60, förort 0.53,
dumpa 0.48, exportera 0.47, fru 0.46, skär 0.46.

## Decision
The pre-registered success bar (mean within-word AUC >= 0.60) is NOT met: 0.574 < 0.60. The sign is
positive and the seed-averaged interval over words ([0.508, 0.644]) sits just above chance, so there is weak
evidence of transfer, but it is inconsistent across words (four words are at or below chance) and the
official F1 (0.39) is only slightly above the 0.361 prior and below the Swedish leave-one-word-out frozen
baseline (0.40-0.45). Not established as a useful system; reported as weak, partial transfer.

## Consequences
English-trained definition matching does carry a small, real signal into Swedish for some words, but not
enough to claim a working zero-shot matcher for unseen words. Tables:
`reference/results/transfer_frozen_*_adr0027.csv`. The per-word SVM (0.746) remains the only usable system, and
only for the ten words it was trained on.
