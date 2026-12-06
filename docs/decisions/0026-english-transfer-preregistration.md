# 0026. Pre-registration: train a definition matcher on English, test zero-shot on Swedish

Status: proposed (written and committed BEFORE any training run for this experiment)

## Question
ADR 0023 showed the Swedish dev set (one definition per word) cannot teach a word-agnostic matcher.
Can a cross-encoder trained on English usages with *several* sense definitions per lemma
(generated sentences, Zenodo 10.5281/zenodo.21703081, CC-BY-4.0; definitions joined by `sense_id` from
ChangeIsKey/historical-word-usage-generation `gpt4_predictions.jsonl`, 100% coverage) match
Swedish usages to Swedish definitions of words it has never seen?

## Fixed design (no changes after seeing results)
* Data pins: `sentences.zip` sha256 5a7bc03a...82d5; definitions file at repo commit
  (sha256 19849d77...4e86), repo commit 1f0213b9b85f088d31de1e6d33a805aa2f0333db. Downloaded by the job itself, never committed.
* Pairs: ~30,000 English usages from training lemmas (uniform over senses); each gives one positive
  (own definition) and one negative (another sense of the same lemma) = ~60,000 pairs. 10% of lemmas are
  held out as an English validation set. Rows with invalid offsets are dropped. Lemmas with one sense are unused.
* Model: XLM-R-base cross-encoder over ("lemma: definition", usage with target marked), 2 epochs, lr 2e-5.
* Test: all 1,983 Swedish dev usages scored against their word's Swedish definition, zero-shot (no Swedish
  training, no Swedish threshold tuning). Seeds 42, 100, 2026.
* Threshold: chosen on the English validation pairs only (maximising macro-F1); also report 0.5.

## Metrics
Primary: mean within-word AUC over the ten Swedish words (threshold-free, immune to class imbalance).
Secondary: pooled AUC; official F1 at the English-validation threshold and at 0.5; the global-prior baseline
is 0.361 official F1 (ADR 0023). Sanity: English-validation AUC (must be clearly above 0.5, else the model did
not learn the English task and a Swedish failure is uninterpretable).

## Decision rules
* Stop rule: if seed 42 has mean within-word Swedish AUC < 0.52, stop and record a negative result.
* Success: mean within-word AUC >= 0.60 averaged over the three seeds, with a bootstrap 95% interval over
  words whose lower bound exceeds 0.5. Anything weaker is reported as not established.
* No claim about "words not in the dataset" beyond what this single cross-lingual test supports.

## Not allowed afterwards
Changing sample sizes, epochs, thresholds, seeds, metrics or the success bar after seeing Swedish results.

## Run 1 outcome (seed 42, recipe exactly as pre-registered): INVALID
English validation AUC 0.494, accuracy 0.500 (4,000 pairs), predicted-positive rate on Swedish 1.0: the
model collapsed to a constant output and did not learn the English task. The pre-registered sanity condition
(English validation AUC clearly above 0.5) failed, so the Swedish result (mean within-word AUC 0.524,
interval [0.464, 0.593]) is uninterpretable and supports no conclusion either way. The stop rule (< 0.52)
is not triggered by 0.524, but the sanity failure takes precedence. Recorded, not hidden.

## Amendment A (written before any further run; motivated only by the English-validation failure)
The training recipe may be repaired, but ONLY by looking at English validation numbers:
* Repair runs are English-only (`english_only: true`): the Swedish data is not scored at all, so it cannot
  influence the recipe.
* Allowed knobs: learning rate in {2e-5, 3e-5, 5e-5}, epochs in {2, 3, 4}, batch size in {16, 32}. At most four
  repair attempts. Training loss is logged to diagnose plateaus.
* Acceptance: the first recipe whose English validation AUC reaches 0.75 is frozen. If none reaches it in four
  attempts, the idea is recorded as not trainable under free-tier constraints and no Swedish run is made.
* After freezing, the final run uses seeds 42/100/2026 with the ORIGINAL success bar (mean within-word Swedish
  AUC >= 0.60, bootstrap lower bound > 0.5) and the original stop rule. Every attempt is reported.

## Repair log (amendment A) and status of the fine-tuned cross-encoder
* Attempt 1 (lr 3e-5, batch 16, 2 epochs, English only): training loss stayed at 0.693 for all 7,500 steps;
  English validation AUC 0.505. Failed.
* Diagnostic A (64 usages, 20 epochs): loss fell from 0.65 to 0.01, so the training loop works; the failure is
  an optimisation plateau, not a code bug.
* Diagnostic B (frozen XLM-R features + logistic regression, 12k pairs): English validation AUC 0.682 (cosine
  alone 0.540), so the English task is learnable and the data carries signal.
* Decision: the fine-tuned cross-encoder is left UNRESOLVED (not proven impossible): three of the four allowed
  repair attempts are unused, deliberately, to conserve free-tier GPU quota. The Swedish test was never scored
  for any repair run. A cheaper system that passed its English sanity check is pre-registered in ADR 0027.
