# Results summary: SemEval-2027 Task 3 (Swedish)

All scores are **development-set cross-validation** results on the ten Swedish development words (1,983
usages). No hidden-test score exists. "Official F1" is the task metric: two-class macro F1 within each
word, averaged over words. Seeds 42/100/2026 unless stated. Every experiment below is also recorded in
`docs/decisions/` (ADRs 0001-0027) with its numbers in `reference/results/`.

## 1. Headline

| Task | Result | Notes |
|---|---|---|
| Subtask 2 (seen words), seed 42 | **0.7633** | Reproduces the original exactly (0 of 1,983 predictions differ) |
| Subtask 2 (seen words), mean of 3 seeds | **0.7457 ± 0.0153** | The honest figure to quote |
| Subtask 1a (B-cubed F1) | **0.6694** | Label-free clustering; identical clusters to the original |
| Subtask 1b (Spearman) | **0.4229** | 60 eligible adjacent-period pairs |
| Subtask 2 on unseen words | **no working system** | Best attempt 0.39 official F1 vs 0.361 prior (section 5) |

The per-word SVM system applies only to the ten words it was trained on. It cannot score other words or
languages.

## 2. Reproduction (parity with the original project)

| Check | Result |
|---|---|
| Subtask 2 on CPU | 0 label disagreements, official F1 0.7632764947919356 |
| Subtask 2 on a Colab T4 GPU | identical (0 disagreements) |
| Subtask 2 from a fresh install of the built wheel, outside the repo | identical |
| Subtask 1a / 1b | 0.66944 / 0.42288, cluster assignments identical |
| Metrics vs the vendored official evaluator | agree on perturbed predictions, multi-sense gold included |

## 3. Baselines and ablations (Subtask 2, seen words, 3 seeds)

Same grouped splits for every system. "Δ" is the paired difference against the reference per word;
"CI excl. 0" means its bootstrap interval excludes zero.

| System | Official F1 | Δ vs reference | Note |
|---|---|---|---|
| Majority class | 0.454 | -0.291 | CI excl. 0 |
| TF-IDF + logistic regression | 0.653 | -0.093 | CI excl. 0 |
| TF-IDF + linear SVM | 0.659 | -0.087 | CI excl. 0 |
| **Reference: frozen XLM-R + per-word poly SVM** | **0.746** | | |
| Layers 9-12 only | 0.735 | -0.011 | within noise |
| Layers 5-8 only | 0.731 | -0.015 | CI excl. 0 |
| Whole-window pooling | 0.716 | -0.030 | within noise |
| No feature scaling | 0.715 | -0.030 | within noise |
| Linear kernel | 0.735 | -0.011 | within noise |
| No class weights | 0.738 | -0.008 | within noise |
| Global threshold only | 0.726 | -0.020 | CI excl. 0 |
| Per-word threshold only | 0.747 | +0.001 | within noise |
| No calibration (threshold 0.5) | 0.713 | -0.032 | CI excl. 0 |

Reading: the majority rule has 0.82 pooled accuracy but 0.45 official F1, so the metric exposes
minority-class failure. Contextual embeddings add about 9 F1 points over classical TF-IDF. Threshold
calibration is the component with the clearest contribution.

## 4. Attempts to improve Subtask 2 on seen words

| Experiment | Result | Verdict |
|---|---|---|
| Layer sweep: 12 single layers + 9 groups (ADR 0021) | best: layers 11-12 0.759 (+0.013), layers 6-9 + 12 0.759 (+0.013); same direction on unseen seeds 7/13/99 (+0.012 / +0.014) | Suggestive, not confirmed (21 variants, intervals touch or include zero) |
| SVM settings: C in {0.1, 0.3, 3, 10}, degree 1/3, RBF | none above the reference (0.731-0.745; RBF 0.61-0.70) | Reference is on a plateau |
| Pre-declared score-averaging ensembles (ADR 0024) | best `ens_ref_last2_split` 0.7575 vs 0.7450 over 6 seeds (+0.0125); 8 of 10 words improve; Holm p = 0.076 | Not adopted (suggestive) |
| Multi-task fine-tuned XLM-R, per-word heads (3 seeds) | 0.7541 ± 0.0016; Δ +0.008, CI [-0.034, +0.056], p = 0.74 | Not better; far more stable across seeds (SD 0.0016 vs 0.0153) |
| Pre-registered majority vote: SVM + ensemble + fine-tune (ADR 0025) | 0.7537; Δ +0.008, CI [-0.0002, +0.016]; Holm p (5 tests) = 0.39 | Not adopted |

The fine-tune is much better on some words (`exportera` 0.882 vs 0.670, `dumpa` 0.774 vs 0.723) and much
worse on others (`fröken` 0.541 vs 0.841), which is why averaging helps little. Four different methods land
within about one point of each other: roughly 0.75 is the ceiling with this data.

## 5. Words the model has not seen

| System (leave-one-word-out, official F1) | Result |
|---|---|
| Global prior | 0.361 |
| Frozen pair features + shared logistic regression (6 settings) | 0.398-0.447 |
| Fine-tuned XLM-R cross-encoder on Swedish, seed 42 | 0.330 (learns word priors; within-word AUC 0.37-0.58, pooled 0.40) |
| Frozen usage-definition cosine, within-word AUC | 0.43 (target tokens), 0.54 (whole window) |

Cause: with one definition per word, the word identity predicts the label, and nine definitions are too
few to learn "matches this definition" (ADR 0023).

### Training on the English data (ADR 0026, ADR 0027)

Data: 672,420 generated English sentences, 2,345 lemmas, 11,710 senses; definitions joined by `sense_id`
from a public file (100% coverage); 469 rows with invalid offsets dropped. Used by the job at run time,
hash-pinned, never committed.

| Experiment | Result | Verdict |
|---|---|---|
| Fine-tuned cross-encoder, English to Swedish, run 1 | English validation AUC 0.494, accuracy 0.50, constant output | Invalid: model learned nothing, Swedish result uninterpretable (0.524 AUC) |
| Repair attempt 1 (English only, lr 3e-5, batch 16) | loss stayed 0.693 for 7,500 steps; English AUC 0.505 | Failed |
| Diagnostic: memorise 64 usages | loss 0.65 to 0.01 | Training loop is sound |
| Diagnostic: frozen features + logistic regression, English | validation AUC 0.682 (cosine 0.540) | English task is learnable; fine-tuning hit an optimisation plateau |
| **English-trained frozen-feature matcher, zero-shot on Swedish** | English validation AUC 0.72; Swedish mean within-word AUC **0.574**, CI [0.508, 0.644]; official F1 0.39 | Pre-registered bar (0.60) not met: weak, partial transfer |

Per Swedish word (mean AUC): `herre` 0.77, `suga` 0.75, `fröken` 0.63, `kvinna` 0.60, `motiv` 0.60,
`förort` 0.53, `dumpa` 0.48, `exportera` 0.47, `fru` 0.46, `skär` 0.46. The fine-tuned cross-encoder
remains unresolved (three of four allowed repair attempts deliberately unused to conserve free-tier GPU
quota); it is not proven impossible.

## 6. Achievements

**Correctness and reproducibility**
- One installable package (`semchange`) with a CLI, built as a wheel that bundles the data, configs and
  reference results; verified from a clean install.
- Exact reproduction of the original results on CPU, on a Colab GPU and from the wheel.
- Fold splits that no longer depend on a scikit-learn version quirk (the algorithm is kept in the project);
  without this the original 76.33% could silently stop reproducing.
- One metric implementation, validated against the official evaluator, with explicit handling of Subtask 1
  gold labels that carry several senses (13% of usages).
- A content-addressed feature cache (no stale vectors), no gold information in clustering, and leakage-safe
  grouped splits.

**Honest evidence**
- Every comparison uses identical splits and several seeds, with paired intervals and exact tests.
- Three experiments were pre-registered (rules and adoption bars committed before results): the ensembles,
  the fusion, and the English transfer. None cleared its bar, and each outcome is recorded as it came out.
- A failed run was written up as invalid instead of being reported or silently replaced.
- The seen-word score is reported as 0.7457 ± 0.0153 over three seeds, with the single-seed 0.7633 labelled
  as such; its scope (seen words only) is stated everywhere it appears.

**Understanding the model**
- Identified why the per-word system cannot handle new words and measured it: unseen-word performance is near
  the prior with the Swedish data alone, and only weakly above it after English training.
- Located the limits: four different methods plateau around 0.75; only threshold calibration clearly matters;
  weak classes are the rare sense of each word.
- Found that the English data can be paired with definitions (100% coverage) and that frozen features carry
  real definition-matching signal there (AUC 0.72).

**Engineering and tooling**
- Four notebooks (data overview, selective EDA with observation, interpretation and modelling implication,
  baselines, error analysis) that run clean against the package.
- An offline workbench rebuilt in about 600 lines (overview, senses and change, ablations, corpus explorer,
  live Subtask 2 studio), with tests for routing, filters, limits and path traversal.
- An optional Colab GPU runner (feature extraction 8 s on a T4 vs 80 s on CPU), hardened after real failures:
  readiness wait, transfer retries with fallback, no silence limit, and redaction of URLs and tokens. It
  stores and reads no credentials.
- 72 fast tests plus slow parity tests, ruff and mypy clean, and 27 decision records.

## 7. Limitations

- Ten words and about 2,000 usages: intervals are wide and gains under about two F1 points are not reliable.
- All numbers are development CV; the architecture was selected on this data.
- The per-word system needs labelled examples of every word it predicts; there is no validated way to classify
  new words or languages. The official English set (30 words) and other languages were not available to us.
- The generated English data is synthetic, and its definitions come from a repository whose licence I did not
  verify. It is kept outside the project repo and should be checked before any submission.
- The shared-task data terms are unverified; the Swedish files are committed in the local repo.
- The fine-tuned cross-encoder was not brought to convergence (see section 5).
- Subtask 1 scores were not improved, and the retrieval baselines (BM25, dense) from the original project were
  not carried over.

## 8. Reproduce

```bash
uv sync --extra dev --extra notebooks
uv run semchange features                       # fill the feature cache (CPU ~1.5 min)
uv run semchange reproduce subtask2             # 0 disagreements, F1 0.7633
uv run semchange compare                        # baselines + ablations, 3 seeds
uv run semchange sweep layers|svm|ensembles     # sweeps (ADR 0021, 0024)
uv run semchange run configs/lolo_prior.yaml    # unseen-word protocol
uv run semchange colab run configs/finetune_multitask.yaml --gpu T4   # GPU experiments
uv run semchange colab run configs/transfer_frozen_en_to_sv.yaml --gpu T4   # English transfer
uv run semchange ui --open-browser
```
