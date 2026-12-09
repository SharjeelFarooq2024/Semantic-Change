# Progress.md: complete hand-off for generating the LaTeX report and the README

**Audience:** an AI (or person) who must write (1) a research-paper-style **LaTeX report** and (2) a fully
clear **README.md** for this project, using only the facts in this file and the files in this folder.
**Rule zero:** never state a number, claim or citation that is not supported here or in a file named here.
If something is missing, say it is missing; do not invent it.

---------------------------------------------------------------------------------------------------

## 0. How to use this file

1. Read sections 1-4 for context, section 12 (claims policy) before writing anything.
2. Take every number from sections 5-9 (all sourced). Exact files are listed in section 14.
3. Build the LaTeX report following section 10 (section-by-section spec) and the README following section 11.
4. Run the "Self-check list" at the end of section 12 before finishing.

Project folder (this folder): `semantic_change/`. Package: `semeval-semchange`, import `semchange`, CLI `semchange`.
Everything here is a **development-set** study; no hidden-test score exists.

---------------------------------------------------------------------------------------------------

## 1. Project snapshot

| Item | Value |
|---|---|
| Shared task | SemEval-2027 Task 3, *Semantic Change Across Multiple Time Periods* |
| Language studied | Swedish development set only (10 target words, 1,983 usages, 10 time periods 1880-2023) |
| Core system | Frozen multilingual XLM-R-base features, per-word SVM heads, threshold calibration (Subtask 2); unsupervised clustering (Subtask 1) |
| Headline (seen words) | Subtask 2 official F1 **0.7457 ± 0.0153** (3 seeds); seed 42 = **0.7633** |
| Subtask 1 | 1a B-cubed F1 **0.6694**; 1b Spearman **0.4229** |
| Unseen words | **No working system** (best attempt 0.574 mean within-word AUC, below the 0.60 bar set in advance) |
| Honest status | Same accuracy as the original team's model; gains are in correctness, reproducibility, evidence quality and understanding |
| Code state | 90 fast tests pass (+5 slow parity tests), ruff and mypy clean, every public symbol has a docstring, 28 decision records |
| Compute used | Laptop CPU (12 logical cores, 7.2 GB RAM); free-tier Google Colab T4 GPU |

What the project is, in one paragraph: a team's three-assignment codebase was re-implemented from scratch as one
installable Python package with a CLI. The original results were reproduced exactly, then evaluated far more
rigorously (shared splits and seeds, paired uncertainty, pre-registered experiments). Several attempts to improve
accuracy were made; none passed its own pre-declared bar, and each outcome is reported as it came out. A key
limitation was identified and measured: per-word heads cannot score words or languages they were not trained on.

---------------------------------------------------------------------------------------------------

## 2. Assignment requirements (what the report is graded on)

The three course PDFs (`Assignment_1/2/3 ...pdf`, outside this folder) define the deliverables. Grading principle
stated in each: *evidence quality matters more than the best score*.

### Assignment 1 (task and data understanding, baselines)
Report sections: 1 Introduction and task definition; 2 Related work; 3 Dataset; 4 Exploratory data analysis;
5 Feature engineering; 6 Baseline models; 7 Evaluation setup; 8 Results; 9 Error analysis; 10 Discussion; 11 Next steps.
Checklist: black-box and white-box task understanding; dataset statistics and quality checks; justified selective EDA
(about 4-8 feature groups) interpreted as **Observation -> Interpretation -> Modeling implication**; single PDF of EDA
plots (no captions, self-explanatory titles/axes); a classical baseline with task features; a pretrained-model
baseline; correct understanding of the official metric; literature grounded in the task paper and 3-5 related papers.

### Assignment 2 (proposed approach and experimental design)
Sections: 1 Proposed approach; 2 Method justification (table: evidence -> design decision -> expected effect);
3 System architecture (diagram: raw input, preprocessing, representation, model components, prediction, evaluation;
mark trainable vs frozen parts); 4 Comparison systems (majority/simple, classical ML, pretrained, proposed);
5 Ablation plan (hypothesis and expected interpretation each); 6 Evaluation measures (official + secondary +
subgroup/robustness); 7 Experimental protocol (splits, seeds, hardware, leakage prevention, dev vs official eval);
8 Initial implementation; 9 Preliminary results; 10 Reproducibility and limitations; 11 Planned experiments.

### Assignment 3 (final research paper; this is what the report should follow)
Required paper structure (LaTeX/Overleaf, BibTeX, math notation, labelled tables/figures, cross-references):
1 Title and Abstract; 2 Introduction and Research Questions; 3 Related Work; 4 Task and Dataset; 5 Proposed Method;
6 Experimental Setup; 7 Results; 8 Ablation and Error Analysis; 9 Comparison with Relevant Work;
10 Discussion and Limitations; 11 Conclusion and Future Work; 12 References.
Checklist items: completed experiments; all comparison systems reported; ablations completed **and interpreted**;
quantitative error analysis with representative examples (categories defined **before** picking examples);
comparison with baselines and relevant work (state direct / approximate / non-comparable); official and secondary
metrics reported consistently; repeated-run/statistical reliability (mean ± SD, intervals, tests); clear findings,
limitations and threats to validity; reproducibility package; consistent references/tables/figures.
Also requested (out of scope of this project folder unless produced separately): presentation slides, demo.

---------------------------------------------------------------------------------------------------

## 3. The task, data and metrics

### 3.1 Subtasks (official definitions, from the task website)
* **Subtask 1, diachronic word sense induction.** Input per usage: sentence, target word, publication year (and a
  textual definition is mentioned for the setting). Output: sense/cluster assignment; several senses per usage are
  allowed. **1a** sense assignment scored by BCubed F1; **1b** sense dynamics scored by Spearman correlation over
  Jensen-Shannon divergence between consecutive periods.
* **Subtask 2, hypothesis-driven change detection.** Given a target sense definition, label each usage 1 (expresses
  the sense) or 0. Scored by average F1.
* Benchmark: six languages (Swedish, English, Italian, Spanish, Dutch, Russian), ten periods about 1880-2023, about
  120,000 human annotations; Swedish 40 target words plus 10 development words, English 30, the others 15 each.
  Training data was announced for 1 September 2026; evaluation window 10-31 January 2027 (Subtask 1: 10-21 Jan,
  Subtask 2: 22-31 Jan). Data and evaluation are hosted on Codabench (competition 17510); **we could not access the
  Codabench files** (they need a registered account), so no official English or other-language data was used.

### 3.2 Development data used (Swedish)
Files in `data/raw/dev/SV/`: `usages.jsonl` (word, sentence_id, text, character offsets `start`/`end`, pos,
period_label, year), `definitions.jsonl` (one definition per word), `subtask1.jsonl` (gold sense ids, a list per
usage), `subtask2.jsonl` (binary label per usage), `usages_count.tsv` (usages per word and period).
Offsets are zero-based half-open: `text[start:end]` is the target occurrence. SHA-256 checksums: `data/MANIFEST.sha256`.

Per-word statistics (1,983 usages total):

| Word | Usages | Positives | Positive rate | Periods covered |
|---|---|---|---|---|
| fröken | 174 | 10 | 0.057 | 10 |
| herre | 283 | 20 | 0.071 | 10 |
| motiv | 291 | 53 | 0.182 | 10 |
| suga | 129 | 24 | 0.186 | 5 (modern) |
| kvinna | 290 | 66 | 0.228 | 10 |
| skär | 98 | 27 | 0.276 | 5 (early) |
| dumpa | 145 | 45 | 0.310 | 5 (modern) |
| förort | 150 | 74 | 0.493 | 5 (modern) |
| fru | 274 | 245 | 0.894 | 10 |
| exportera | 149 | 141 | 0.946 | 5 (modern) |

Periods and usage counts: 1880-1883: 163; 1888-1891: 139; 1896-1899: 162; 1904-1907: 141; 1912-1915: 163;
2006-2007: 239; 2010-2011: 243; 2014-2015: 252; 2018-2019: 239; 2022-2023: 242. (The modern-only words are dumpa,
exportera, förort, suga; skär only has the early periods; the other five cover all ten.)
Subtask 1 gold is **multi-sense**: 1,721 usages have one sense, 244 have two, 18 have three (262 = 13%).
Near-duplicate contexts (token-set Jaccard >= 0.80): 20 usages in multi-member groups, largest group 4.

### 3.3 Metrics (define these in the report with math)
* **Official Subtask 2 F1.** For each word w, F1_w = mean of the F1 of class 0 and class 1 (two-class macro F1,
  computed over the labels present). Official F1 = (1/|W|) * sum_w F1_w. Unweighted over words, so every word's
  minority class matters equally. Secondary: pooled macro F1, accuracy, per-word F1, AUC.
* **Subtask 1a.** BCubed precision, recall and F1 per word (items may have several gold senses, compared as sets),
  macro-averaged over words.
* **Subtask 1b.** For each word and adjacent observed periods p, p', the base-2 Jensen-Shannon distance between the
  sense distributions (a usage with k senses adds 1/k to each); Spearman correlation between predicted and gold
  distances over pairs where both periods have >= 10 usages.
* Our implementation (`src/semchange/eval/metrics.py`) is tested against the vendored official evaluator
  (`src/semchange/_vendor/official/`, repository ChangeIsKey/semeval2027-task3, commit
  `0e69238bf8b69b4ea0933627ed14e6ca2769d670`).
* Uncertainty tools: paired bootstrap over words (10,000 resamples, 95% interval), exact two-sided sign-flip test over
  the ten words, Holm correction across the comparisons made.

---------------------------------------------------------------------------------------------------

## 4. Method (the reference system and every variant)

### 4.1 Data flow (use for the architecture diagram; mark frozen vs trainable)
raw usage (text, target span, word, period) -> context window of +-160 characters around the target -> pinned
tokenizer (max 512 tokens) -> **frozen** XLM-R-base encoder -> per-layer hidden states -> mean over the target's
sub-word tokens -> layer pooling -> L2 normalisation -> per-word **trainable** classifier -> score -> per-word
**calibrated** threshold -> binary prediction -> official evaluation. Subtask 1 branches after the features:
cosine distance -> average-linkage clustering -> silhouette-selected cluster count -> sense proportions per period
-> JSD between adjacent periods.

### 4.2 Reference system (Subtask 2)
| Component | Setting |
|---|---|
| Encoder | `FacebookAI/xlm-roberta-base`, revision `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`, file hashes verified, fp32, frozen |
| Input | Annotated target occurrence plus up to 160 characters each side |
| Pooling | Mean of target sub-word states over layers 9-12, concatenated with the mean over layers 5-8; L2-normalised; 1,536 dimensions |
| Classifier | One StandardScaler + polynomial SVM per word: C=1, degree 2, coef0=1, gamma="scale", class_weight="balanced"; a word whose training labels are constant gets a constant score |
| Thresholds | Fitted on **inner** out-of-fold scores: global cutoff on a 77-point grid (0.025-0.975) maximising mean per-word macro F1; per-word candidates at midpoints between observed scores (only cutoffs giving both classes when both exist); final t_w = 0.5 * t_global + 0.5 * t_local |
| Splits | Near-duplicate groups (Jaccard >= 0.80) kept together; StratifiedGroupKFold stratified by word x label; 5 outer folds, 3 inner folds; inner seed = seed + 10 * outer fold |
| Seeds | 42, 100, 2026 (confirmation seeds 7, 13, 99 where stated) |

The fold algorithm is kept inside the project (`src/semchange/data/grouped_kfold.py`, ADR 0018) because newer
scikit-learn versions changed the shuffle behaviour and would silently change every fold and threshold.

### 4.3 Subtask 1 system
Per word: usages sorted by sentence id; features = the same 1,536-d vectors; cosine distance; average-linkage
hierarchical clustering; cluster count k in 2..40 chosen by maximum silhouette; if the best silhouette < 0.05 the word
becomes one cluster. No gold labels are used. (An earlier baseline in the original team's code chose k from gold sense
counts, which is a leak; it is not used here.)

### 4.4 Comparison systems
Majority class per word (no calibration); TF-IDF (word 1-2-grams + char 2-5-grams) with per-word logistic regression;
same with per-word linear SVM; the reference system; 9 ablations (section 6.2). Further attempted improvements:
layer/SVM sweeps, score-averaging ensembles, a multi-task fine-tuned XLM-R, a majority-vote fusion (section 7).
Unseen-word systems: global prior, frozen pair-feature logistic regression, a fine-tuned cross-encoder, and an
English-trained frozen-feature matcher (section 8).

### 4.5 Software and hardware (for the setup section)
Python 3.11.17; numpy 2.4.6; pandas 3.1.2; scipy 1.17.1; scikit-learn 1.9.1 (the original results used 1.7.2
fold behaviour, reproduced in-project); torch 2.15.0 (CPU build locally); transformers 5.25.0; pydantic 2.14;
typer 0.29; uv 0.13.10. Hardware: laptop CPU, 12 logical cores, 7.2 GB RAM; free-tier Colab T4 GPU.
Measured costs: feature extraction for all 1,983 usages 79 s on CPU vs 8 s on a T4; one nested-CV Subtask 2 run about
18 s on cached features; the 13-system comparison for 3 seeds about 72 s; each sweep about 71 s; the fine-tuning
experiments took tens of minutes per job on the T4 (not timed precisely).

---------------------------------------------------------------------------------------------------

## 5. Reproduction (parity with the original project)

| Check | Result |
|---|---|
| Subtask 2 on CPU | 0 label disagreements of 1,983; official F1 0.7632764947919356 |
| Subtask 2 on a Colab T4 | identical, 0 disagreements |
| Subtask 2 from a fresh install of the built wheel run outside the repo | identical |
| Subtask 1a / 1b | 0.6694384712011272 / 0.42287637187948574; cluster assignments identical to the original |
| Subtask 1a detail | precision 0.6617, recall 0.7330 |
| Original multi-seed figure (their report) | 74.60 ± 1.49; ours 74.57 ± 1.53 (seeds 42/100/2026) |

The original project's own seed-42 per-word F1 (reference): dumpa 0.723, exportera 0.670, fru 0.680, fröken 0.841,
förort 0.827, herre 0.585, kvinna 0.836, motiv 0.920, skär 0.673, suga 0.880.

---------------------------------------------------------------------------------------------------

## 6. Baselines, ablations and sweeps (Subtask 2, seen words)

### 6.1 Systems (mean over seeds 42/100/2026; file `reference/results/comparison_dev_cv_seeds_42_100_2026.csv`)

| System | Official F1 | SD | Pooled macro-F1 | Accuracy | Δ vs reference | 95% CI of Δ |
|---|---|---|---|---|---|---|
| Majority class | 0.4543 | 0.0017 | 0.7829 | 0.8169 | -0.2914 | [-0.3623, -0.2164] |
| TF-IDF + logistic regression | 0.6525 | 0.0063 | 0.8406 | 0.8509 | -0.0932 | [-0.1439, -0.0425] |
| TF-IDF + linear SVM | 0.6589 | 0.0094 | 0.8397 | 0.8492 | -0.0868 | [-0.1375, -0.0340] |
| **Reference (frozen XLM-R + per-word poly SVM)** | **0.7457** | 0.0153 | 0.8728 | 0.8818 | | |

### 6.2 Ablations (same file)

| Ablation (hypothesis: the component helps) | Official F1 | SD | Δ vs ref | 95% CI | Excludes 0? |
|---|---|---|---|---|---|
| Layers 9-12 only | 0.7346 | 0.0176 | -0.0111 | [-0.0248, +0.0023] | no |
| Layers 5-8 only | 0.7310 | 0.0103 | -0.0148 | [-0.0263, -0.0018] | yes |
| Whole-window pooling instead of target sub-words | 0.7159 | 0.0146 | -0.0298 | [-0.0708, +0.0096] | no |
| No feature scaling | 0.7154 | 0.0046 | -0.0303 | [-0.0650, +0.0024] | no |
| Linear kernel | 0.7352 | 0.0060 | -0.0105 | [-0.0220, +0.0004] | no |
| No class weights | 0.7384 | 0.0145 | -0.0073 | [-0.0159, +0.0028] | no |
| Global threshold only | 0.7259 | 0.0212 | -0.0198 | [-0.0366, -0.0064] | yes |
| Per-word threshold only | 0.7465 | 0.0027 | +0.0008 | [-0.0133, +0.0150] | no |
| No calibration (fixed 0.5) | 0.7134 | 0.0088 | -0.0323 | [-0.0638, -0.0065] | yes |

Interpretation to report: only threshold calibration (global-only and none), and dropping the upper layers, have
intervals excluding zero; the rest are within noise with ten words and three seeds. **Update (ADR 0028):** after
Holm correction of exact sign-flip tests over the nine ablations, none is significant at 0.05 (closest: global
threshold only, Holm p = 0.053; no calibration 0.42). Calibration is the clearest effect, not an established one.
Definition-retrieval baselines (Assignment 2 proposal) on the same splits: BM25 0.4575, dense (XLM-R cosine)
0.4588, RRF hybrid 0.4678; every baseline is worse than the reference after Holm (p <= 0.020). The majority rule has the
highest pooled accuracy-style scores but the lowest official F1: the metric exposes minority-class failure.
Intervals condition on the same out-of-fold predictions and ignore retraining variance.

### 6.3 Layer sweep (ADR 0021; files `sweep_layers_seeds_42_100_2026.csv`, `sweep_layers_confirm_seeds_7_13_99.csv`)
Official F1 (seeds 42/100/2026). Single layers 1..12: 0.6148, 0.6393, 0.6598, 0.6856, 0.7161, 0.7339, 0.7239,
0.7177, 0.7101, 0.7413, 0.7573, 0.7539. Groups: last4 (9-12) 0.7346; last2 (11-12) 0.7587; mid4 (5-8) 0.7310;
low4 (1-4) 0.6568; all12 0.7279; layers 8-12 0.7305; layers 6-9 plus 12 0.7590; upper+low 0.7214. Reference 0.7457.
Best two: last2 +0.0130 (CI [-0.0038, +0.0310]); layers 6-9+12 +0.0132 (CI [+0.0004, +0.0279]).
Confirmation on unseen seeds 7/13/99 (reference 0.7443): last2 0.7562 (+0.0120, CI [-0.0072, +0.0378]);
layers 6-9+12 0.7582 (+0.0140, CI [+0.0017, +0.0290]); layer 11 0.7536; layer 12 0.7527.
Verdict: suggestive (21 variants compared), not confirmed.

### 6.4 SVM sweep (file `sweep_svm_seeds_42_100_2026.csv`)
C=0.1: 0.7315; C=0.3: 0.7362; C=3: 0.7444; C=10: 0.7448; degree 1: 0.7443; degree 3: 0.7381; RBF kernel: 0.6985;
RBF C=0.1: 0.6113; RBF C=10: 0.7039. None beats the reference (0.7457); it sits on a plateau.

---------------------------------------------------------------------------------------------------

## 7. Attempts to improve Subtask 2 on seen words

### 7.1 Pre-declared ensembles (ADR 0024; files `sweep_ensembles_*.csv`, `ensembles_pooled_six_seeds.csv`)
Rules fixed before running: exactly three ensembles, no tuning, seeds 42/100/2026 plus 7/13/99, adoption only if the
gain survives Holm correction. Score averaging of per-word SVMs over feature views.

| Ensemble (views) | 3 seeds | unseen seeds | pooled 6 seeds | Δ | 95% CI | sign-flip p | Holm p (3 tests) |
|---|---|---|---|---|---|---|---|
| reference only | 0.7457 | 0.7443 | 0.7450 | | | | |
| ref + last2 | 0.7528 | 0.7470 | 0.7499 | +0.0050 | [-0.0023, +0.0129] | 0.268 | 0.268 |
| ref + last2 + (6-9,12) | 0.7567 | 0.7583 | 0.7575 | +0.0125 | [+0.0029, +0.0251] | 0.027 | 0.076 |
| ref + last2 + (6-9,12) + layer 11 | 0.7568 | 0.7550 | 0.7559 | +0.0109 | [+0.0033, +0.0192] | 0.025 | 0.076 |

Best ensemble: 8 of 10 words improve (largest fröken +0.062; motiv -0.008, skär -0.005). **Verdict: not adopted.**

### 7.2 Multi-task fine-tuned XLM-R (file `finetune_multitask_seeds_42_100_2026.csv`)
Shared encoder fine-tuned on all words, target sub-word pooling over layers 9-12, one linear head per word,
class-weighted BCE, 4 epochs, lr 2e-5 (encoder) / 1e-3 (heads), batch 16, same nested protocol and calibration,
free T4 GPU. Seeds 42/100/2026: **0.7550 / 0.7550 / 0.7523, mean 0.7541, SD 0.0016** (reference SD 0.0153).
Seed-42 pooled macro-F1 0.862, accuracy 0.873. Per word (seed 42, fine-tune vs reference): dumpa 0.774 vs 0.723,
exportera 0.882 vs 0.670, fru 0.588 vs 0.680, fröken 0.541 vs 0.841, förort 0.860 vs 0.827, herre 0.573 vs 0.585,
kvinna 0.817 vs 0.836, motiv 0.912 vs 0.920, skär 0.728 vs 0.673, suga 0.876 vs 0.880.
Versus reference over the three seeds: Δ +0.0084, CI [-0.0338, +0.0562], p 0.736. **Not better on average; far more
stable across seeds; strong on some words, much worse on rare-class words.**

### 7.3 Pre-registered fusion (ADR 0025; file `fusion_preregistered_adr0025.csv`)
Rule written and committed before the fine-tune seeds 100/2026 were seen: majority vote of (reference SVM, ensemble
`ens_ref_last2_split`, fine-tune); Holm correction over five comparisons made in that phase.

| System | Mean F1 | Δ | 95% CI | sign-flip p | Holm p (5) | Words improved |
|---|---|---|---|---|---|---|
| Ensemble | 0.7567 | +0.0110 | [+0.0014, +0.0204] | 0.0625 | 0.3125 | 7/10 |
| Fine-tune | 0.7541 | +0.0084 | [-0.0338, +0.0562] | 0.7363 | 1.0000 | 6/10 |
| Vote of three | 0.7537 | +0.0080 | [-0.0002, +0.0159] | 0.0977 | 0.3906 | 7/10 |

**Verdict: nothing adopted.** Four methods land within about one point (about 0.75): the ceiling with ten words.

---------------------------------------------------------------------------------------------------

## 8. Words the model has not seen (the central limitation)

### 8.1 Why this matters
Per-word heads exist only for the ten Swedish words, so the system cannot score other words or languages. The hidden
test set contains other words and languages. Seen-word scores must never be presented as a measure of that setting.

### 8.2 Leave-one-lemma-out (LOLO): train on nine words, test on the tenth (ADR 0022, 0023)
Word-agnostic systems take the word's definition as input. Thresholds cannot be tuned per word, so one global
threshold is used (or 0.5).

| System | Official F1 (LOLO) |
|---|---|
| Global prior (constant score) | 0.3613 |
| Frozen pair features [u, d, u*d, |u-d|] + shared logistic regression | 0.398-0.447 (C in {0.001, 0.01, 0.1} x calibration off/on; exploratory grid) |
| Fine-tuned XLM-R cross-encoder, seed 42 | 0.3295 |

Diagnostics: the cross-encoder's scores are almost constant within a word (kvinna mean 0.954, SD 0.01; fru 0.114)
with within-word AUC 0.357-0.580 (dumpa 0.464, exportera 0.357, fru 0.371, fröken 0.580, förort 0.457, herre 0.422,
kvinna 0.469, motiv 0.514, skär 0.464, suga 0.414) and pooled AUC 0.403: it learned word priors. Zero-shot cosine
between frozen usage and definition vectors: mean within-word AUC 0.431 (target tokens) and 0.540 (whole window).
Cause: one definition per word means word identity predicts the label; nine definitions are too few to learn
"matches this definition". Files: `lolo_unseen_word_summary.csv`, `lolo_cross_encoder_seed42_per_word.csv`.

### 8.3 English supervision (ADR 0026, 0027)
**Data.** Synthetic generated English sentences, Zenodo record 10.5281/zenodo.21703081 (CC-BY-4.0; Saponara,
Cassotti, Tahmasebi; published 30 July 2026): 672,420 sentences, 2,345 lemmas, 11,710 senses (OED sense ids), ten
20-year slices 1810-1990, fields lemma/sense_id/start/end/pos/year/text; 469 rows with invalid offsets dropped; 2,271
lemmas have >= 2 senses. Definitions come from the public file `gpt4_predictions.jsonl` of the repository
ChangeIsKey/historical-word-usage-generation (commit `1f0213b9b85f088d31de1e6d33a805aa2f0333db`) joined by sense_id:
**100% of senses and rows covered**. Definitions: median 21 words, 95th percentile 50. Pairs: each usage gives a
positive (own sense definition) and a negative (another sense of the same lemma); 10% of lemmas held out for English
validation. Data are downloaded by the job at run time with SHA-256 checks and are **not** stored in this folder.

**Experiments and outcomes (chronological, all recorded in ADR 0026/0027):**
| Step | Result |
|---|---|
| Pre-registration of the cross-encoder experiment | committed before running |
| Run 1 (30,000 usages -> 60,000 pairs, lr 2e-5, batch 32, 2 epochs) | **Invalid**: English validation AUC 0.494, accuracy 0.50, constant output; Swedish AUC 0.524 uninterpretable |
| Amendment A (repair using English validation only; Swedish not scored) | committed before the next run |
| Repair attempt 1 (lr 3e-5, batch 16, 2 epochs) | loss stayed 0.693 for 7,500 steps; English AUC 0.505 |
| Diagnostic A: memorise 64 usages for 20 epochs | loss 0.65 -> 0.01: the training loop works; failure is an optimisation plateau |
| Diagnostic B: frozen features + logistic regression, 12k pairs | English validation AUC 0.682 (cosine only 0.540): the task is learnable |
| Pre-registered frozen-feature matcher (20,000 usages -> 40,000 pairs, C=0.01, 3 seeds) | English validation AUC 0.723 / 0.722 / 0.720 (sanity bar 0.65 passed) |

**Result of the pre-registered frozen-feature matcher on the ten Swedish words (zero-shot)** (files
`transfer_frozen_en_to_sv_adr0027.csv`, `transfer_frozen_per_word_auc_adr0027.csv`):

| Seed | Mean within-word AUC | 95% CI over words | Pooled AUC | Official F1 at English threshold | at 0.5 |
|---|---|---|---|---|---|
| 42 | 0.571 | [0.504, 0.639] | 0.718 | 0.404 | 0.394 |
| 100 | 0.578 | [0.494, 0.664] | 0.572 | 0.390 | 0.376 |
| 2026 | 0.572 | [0.496, 0.647] | 0.568 | 0.389 | 0.385 |
| mean | **0.574** | [0.508, 0.644] | | 0.394 | 0.385 |

Per word (mean AUC): herre 0.77, suga 0.75, fröken 0.63, kvinna 0.60, motiv 0.60, förort 0.53, dumpa 0.48,
exportera 0.47, fru 0.46, skär 0.46. **Pre-registered success bar (mean within-word AUC >= 0.60 with the interval's
lower bound above 0.5) was NOT met**: weak, inconsistent, partial transfer. The fine-tuned cross-encoder on English
remains **unresolved** (three of four allowed repair attempts deliberately unused to conserve free-tier GPU quota);
it is not proven impossible.

---------------------------------------------------------------------------------------------------

## 9. Exploratory data analysis findings and error analysis

### 9.1 EDA (Observation -> Interpretation -> Modeling implication; notebook `notebooks/02_selective_eda`)
1. **Length.** Mean length 178.1 vs 173.9 characters (median 156 vs 155), 31.7 vs 30.7 tokens for label 0 vs 1.
   Not a shortcut; no length feature needed.
2. **Target position.** Relative position 0.458 (label 0) vs 0.505 (label 1): tiny effect.
3. **Overlap with the definition** (Jaccard of content words): 0.0068 (label 0) vs 0.0117 (label 1): positives about
   1.7x higher but tiny in absolute terms: weak lexical cue.
4. **Time.** Sense prevalence drifts: herre falls from 0.29 (early) to 0.00 (modern); motiv about 0.34-0.52 early, then
   0.07-0.13; fröken near 0 in most periods. Period is informative but would not transfer to unseen periods (leave-
   one-period-out would be needed; not run).
5. **Embedding structure.** Label silhouette in the frozen space: mean 0.068 for target sub-word pooling vs 0.037 for
   whole-window pooling; per word target: dumpa -0.012, exportera 0.066, fru 0.170, fröken -0.074, förort 0.093,
   herre 0.088, kvinna 0.090, motiv 0.176, skär 0.036, suga 0.046. Implication: target pooling and a non-linear head.
6. **Class imbalance** (section 3.2) drives everything: majority F1 0.454 although pooled accuracy is 0.817.
7. **Duplicates / OCR.** 20 usages in near-duplicate groups; early periods contain OCR-like noise and old orthography.

### 9.2 Error analysis (reference, seed 42, out-of-fold; notebook `notebooks/04_error_analysis`)
Categories fixed in advance: TP/TN/FP/FN with respect to the defined sense. By word (error rate | recall of defined
sense | recall of other senses): skär 0.276 | 0.593 | 0.775; dumpa 0.248 | 0.689 | 0.780; förort 0.173 | 0.851 |
0.803; kvinna 0.121 | 0.803 | 0.902; herre 0.117 | 0.250 | 0.932; fru 0.102 | 0.963 | 0.345; suga 0.078 | 0.875 |
0.933; motiv 0.052 | 0.962 | 0.945; exportera 0.047 | 0.993 | 0.250; fröken 0.034 | 0.700 | 0.982.
Reading: lowest per-word F1 are herre (recall of the rare defined sense 0.25), exportera, skär and fru; for fru and
exportera the rare class is the **other** sense (negative recall 0.345 and 0.250). By period error: 1880-1883 0.221,
1888-1891 0.144, 1896-1899 0.123, 1904-1907 0.177, 1912-1915 0.153, 2006-2007 0.105, 2010-2011 0.062,
2014-2015 0.075, 2018-2019 0.084, 2022-2023 0.074 (older text with older orthography is harder; period and sense
prevalence are confounded). By length quartile: 0.092, 0.118, 0.098, 0.143 (longest highest). Definition overlap is
zero for most usages so it is analysed as yes/no. The notebook also lists the most confidently wrong false
negatives/positives for qualitative examples. Quote such examples directly from the notebook output; do not invent.

---------------------------------------------------------------------------------------------------

## 10. LaTeX report specification (follow Assignment 3's 12-section paper)

**Format.** One LaTeX document (article class, `booktabs`, `graphicx`, `amsmath`, `hyperref`, `cleveref`), BibTeX
references, numbered and cross-referenced tables/figures, tables for exact numbers, figures for trends. Report means
with SD, 4 decimal places for F1 and 3 for AUC, consistently. Separate measurement (Results) from interpretation
(Discussion). Title suggestion: *Per-Word Heads on Frozen Multilingual Encoders for Diachronic Sense Tasks: What
Transfers to Unseen Words?* (change freely).

| # | Section | Contents (with where the facts are) |
|---|---|---|
| 1 | Abstract | 150-200 words: task; reproduced reference (0.7457 ± 0.0153; seed 42 0.7633; 1a 0.6694; 1b 0.4229); rigorous evaluation; four improvement attempts not significant; unseen-word negative result (0.574 AUC, bar 0.60 not met). No claims of improvement |
| 2 | Introduction and RQs | Motivation: semantic change over ten periods. RQ1: how well do frozen multilingual features + per-word heads solve Subtask 2 and which design choices matter (sections 5-6)? RQ2: do unsupervised clusters recover senses and change (Subtask 1)? RQ3: can a word-agnostic matcher trained on English transfer to unseen Swedish words (section 8)? Contributions: reproducible package, honest evaluation protocol, pre-registered experiments, measured limitation |
| 3 | Related work | Task paper/call (section 13), SemEval-2020 Task 1, LSCD benchmark, usage generation and synthetic data work, multilingual encoders. Only cite section 13 sources |
| 4 | Task and dataset | Sections 3.1-3.3 and 9.1: subtasks, metrics (with equations), data files, per-word table (Table), period coverage figure, multi-sense gold, duplicates, EDA findings |
| 5 | Proposed method | Section 4: architecture diagram (frozen vs trainable), feature recipe, SVM, calibration equation t_w = lambda t_global + (1-lambda) t_local with lambda = 0.5, clustering, comparison systems, the word-agnostic variants. Design-justification table (evidence -> decision -> expected effect), e.g. imbalance -> class weights + calibrated thresholds; target-span pooling -> sense information; near-duplicates -> grouped splits |
| 6 | Experimental setup | Section 4.2/4.5: splits, seeds, nested CV, leakage prevention, hardware, software, runtime, pre-registration practice (ADR 0024-0027), official vs local dev evaluation (dev only; no hidden test) |
| 7 | Results | Section 5 (reproduction), 6.1, 7 (all attempts, with intervals and corrected p-values), subtask 1; main results table + per-word table |
| 8 | Ablation and error analysis | Section 6.2-6.4 and 9.2: hypothesis, result, interpretation for each ablation; interactions; distinguish effects from variance; error categories, quantified, with 2-3 representative examples per category from the notebook output; annotation ambiguity, label noise, OCR, class imbalance |
| 9 | Comparison with relevant work | State clearly: **no numerically comparable published results exist** for this dev set (different data/protocol). Compare to the project's own simple/classical/pretrained baselines (direct); mention SemEval-2020 Task 1 and the 2027 task as related but not comparable (non-comparable). Official 2027 results are not available |
| 10 | Discussion and limitations | Strongest finding: reproducibility plus calibration matters; seen-word score plateau at about 0.75; unseen words not solved; why (one definition per word); threats: ten words, dev-set selection, no hidden test, unverified data licences, synthetic English data, single seed for the cross-encoder, free-tier compute |
| 11 | Conclusion and future work | Concrete next steps: obtain official multi-language training data via the task platform; train a definition-conditioned model on multi-sense data; unfinished cross-encoder recipe; leave-one-period-out; more words |
| 12 | References | Section 13 (verify entries before publishing) |

**Figures to produce** (regenerate with the notebooks or the CSVs; the EDA PDF is generated by running
`notebooks/02_selective_eda`, it is not stored here): (F1) method diagram (draw in TikZ from section 4.1);
(F2) positive rate by word bar chart; (F3) usages per word and period heatmap; (F4) positive rate by period heatmap;
(F5) PCA of target embeddings per word coloured by label; (F6) systems with error bars (from `comparison_*.csv`);
(F7) reference vs fine-tune per-word F1 (section 7.2 numbers); (F8) layer sweep curve (section 6.3);
(F9) error rate by period; (F10) per-word AUC of English-to-Swedish transfer (section 8.3). Figure style: concise
title, labelled axes with units, legend where needed; no separate caption text for the EDA PDF (assignment 1 rule).

---------------------------------------------------------------------------------------------------

## 11. README.md specification (must be fully clear to a newcomer)

Write the README for someone who has never seen the project. Required, in this order:
1. **One-sentence purpose + status line** (development-set results only; no hidden-test score).
2. **Results table** (section 1) and a short "what the numbers mean" paragraph including the seen-words vs
   unseen-words distinction (section 8.1).
3. **Install**: Python >= 3.11; `uv sync --extra dev --extra notebooks`; optional wheel build `uv build` and
   `pip install dist/*.whl`; extras (`retrieval`, `ui`, `notebooks`, `train`, `dev`); the encoder download (about
   1.1 GB, set `HF_HUB_DISABLE_XET=1` if downloads stall); disk and RAM needs (a plain laptop with about 8 GB RAM
   runs everything except large English experiments, which are meant for a GPU).
4. **Quickstart** with the exact commands and expected output: `semchange features`, `semchange reproduce subtask2`
   (expect 0 disagreements, delta 0.0), `semchange compare`, `semchange sweep layers|svm|ensembles`,
   `semchange run configs/lolo_prior.yaml`, `semchange ui --open-browser`, notebooks, tests.
5. **CLI reference table** (commands in `src/semchange/cli.py`) and **config reference** (the YAML files in
   `configs/` and what each `task:` does: subtask2, lolo, finetune, transfer).
6. **Method summary** (section 4) with the architecture in a short list.
7. **Repository layout** (section 14) and what is committed vs generated (`runs/`, `.cache/`, `reports/` are
   generated and git-ignored).
8. **Optional GPU runs on Colab**: needs the separate `colab` CLI signed in; `semchange colab smoke|reproduce|run`;
   free tier allows one GPU at a time; a timed-out provisioning call can leave an untracked VM that blocks the next
   request: check `colab usage` before a run and terminate stray sessions under Runtime -> Manage sessions. The project
   stores and reads no credentials.
9. **Data and provenance**: Swedish dev files with checksums; vendored official evaluator commit; English data and
   definition sources and licences (CC-BY-4.0 for sentences; the definitions' licence is **unverified**); the task
   website's CC BY-NC-ND notice applies to the website content, not stated for the data. Say plainly to check terms
   before redistributing.
10. **Testing and quality**: `uv run pytest` (90 fast tests), slow parity tests (`-m "slow and network"`), notebooks
    with `--nbmake`, `ruff`, `mypy`, docstring enforcement.
11. **Reproducibility notes**: seeds, nested CV, in-project fold algorithm (ADR 0018), numbers identical across CPU/
    GPU/wheel; GPU runs of new code may flip a few borderline predictions.
12. **Known limitations** (section 12.3) and **where decisions are recorded** (`docs/decisions/`, list in section 14).
Keep claims identical to this file. Do not add badges, leaderboards or performance claims not listed here.

---------------------------------------------------------------------------------------------------

## 12. Claims policy, honesty rules and self-check

### 12.1 Allowed claims
* Exact reproduction of the original Subtask 1 and 2 results (CPU, GPU, wheel).
* Seen-word Subtask 2 performance 0.7457 ± 0.0153 (3 seeds), seed-42 0.7633, on **development CV**.
* Threshold calibration is the component with the clearest contribution (bootstrap intervals exclude zero), but
  no single ablation survives Holm correction over the nine ablations (ADR 0028).
* Four different methods reach about 0.75 on seen words; none is shown better than the reference after correction.
* Unseen-word classification is not solved; the best English-trained attempt shows weak partial transfer (0.574 AUC).
* Engineering and evidence-quality improvements listed in section 15.

### 12.2 Forbidden claims
* Any improvement in accuracy over the reference, any "state of the art", leaderboard or hidden-test statement.
* That the system works on other words or languages, or on the official English/other-language data.
* That the ensemble or fine-tune is better (they are not, after correction).
* That the cross-encoder idea is impossible (it is unresolved).
* Any result from the official 2027 English data (never obtained).
* Numbers not in this file. Personal data, names or credentials (none belong in the report).

### 12.3 Limitations to state
Ten words and about 2,000 usages (wide intervals; differences under about two F1 points are not reliable); dev-CV
only and the architecture was selected on this data; per-word heads need labelled examples of each word; the
English data are synthetic and the definitions' licence is unverified; the shared-task data terms are unverified;
one seed for the cross-encoder; free-tier compute; retrieval baselines use pinned XLM-R instead of mE5 (ADR 0028);
Subtask 1 was not improved; leave-one-period-out was not run.

### 12.4 Self-check before finishing
- [ ] Every table number appears in this file or a CSV listed in section 14.
- [ ] Seen-word vs unseen-word scope is stated wherever a score appears.
- [ ] Each ablation has hypothesis, result, interpretation; each negative result is reported.
- [ ] Intervals/tests accompany every "better/worse" statement; multiple-comparison correction mentioned.
- [ ] Direct vs approximate vs non-comparable comparisons are labelled.
- [ ] No unsupported literature claims; references verified (section 13).

---------------------------------------------------------------------------------------------------

## 13. Related work and references (verify each before final submission)

Sources that were seen during this work (use these; mark others as needing verification):
* SemEval-2027 Task 3 *Semantic Change Across Multiple Time Periods*: task website
  `https://www.changeiskey.org/event/2027-semeval/`; ACL Call for Participation
  `https://www.aclweb.org/portal/node/14588` (dated 8 Sept 2026); Codabench competition 17510
  (`https://www.codabench.org/competitions/17510/`). Organisers listed on the call include N. Tahmasebi,
  P. Cassotti, F. Morger, L. Siciliani, E. Calò, P. Mosteiro, S. De Pascale, M. Fedorova.
* Cassotti, P. and Tahmasebi, N. *Sense-specific Historical Word Usage Generation*, Transactions of the
  Association for Computational Linguistics 13, 690-708, 2025, DOI 10.1162/tacl_a_00761 (BibTeX appears in the
  ChangeIsKey/historical-word-usage-generation README).
* Saponara, D., Tahmasebi, N. and Cassotti, P. *Generating Synthetic Data for Lexical Semantic Change Detection Over
  Multiple Time Periods*, CLiC-it 2026; dataset DOI 10.5281/zenodo.21703081 (CC-BY-4.0).
* *The LSCD Benchmark: a Testbed for Diachronic Word Meaning Tasks*, arXiv 2404.00176 (seen in search results;
  check authors and venue before citing).
* Official evaluator: ChangeIsKey/semeval2027-task3 on GitHub, commit 0e69238bf8b69b4ea0933627ed14e6ca2769d670.
Well-known works the author of the report should verify before citing: Conneau et al., *Unsupervised
Cross-lingual Representation Learning at Scale* (XLM-R, ACL 2020); Schlechtweg et al., *SemEval-2020 Task 1:
Unsupervised Lexical Semantic Change Detection* (SemEval 2020); BCubed clustering metrics (Bagga and Baldwin 1998;
Amigó et al. 2009); Pedregosa et al. 2011 (scikit-learn); Wolf et al. 2020 (Transformers). Do not cite anything
else without confirming it exists.

---------------------------------------------------------------------------------------------------

## 14. Repository map and where each fact lives

```
semantic_change/
  Progress.md            this file
  README.md              current README (to be regenerated per section 11)
  RESULTS_SUMMARY.md     shorter results summary written during the project
  pyproject.toml, uv.lock, .python-version, jupytext.toml, .pre-commit-config.yaml, .github/workflows/ci.yml
  src/semchange/
    data/        load.py (validation), groups.py (near-duplicates), grouped_kfold.py + splits.py (protocols),
                 stats.py (EDA stats), english.py (pinned English download and pair building)
    features/    encoder.py (pinned XLM-R), extract.py (per-layer states), pooling.py, cache.py, definitions.py
    models/      frozen_svm.py, calibration.py, baselines.py, clustering.py, ensemble.py, cross_encoder.py,
                 finetune.py, pair_heads.py
    eval/        metrics.py (official metrics), protocols.py (nested CV, leave-one-word-out), stats.py (tests)
    pipelines/   subtask1.py, subtask2.py, compare.py, sweep.py, fusion.py, lolo.py, finetune.py, transfer.py,
                 analyze.py, reproduce.py
    ui/          offline workbench (server.py, service.py, live.py, static/)
    colab/       runner.py (optional GPU runner that shells out to the `colab` CLI)
    cli.py, config.py (validated YAML configs), paths.py (data/reference/cache locations), runs.py (run folders)
    _vendor/official/   the official evaluator, unmodified, with provenance.json
  configs/       frozen_svm.yaml, lolo_prior|pair_lr|cross_encoder.yaml, finetune_multitask.yaml,
                 transfer_en_to_sv.yaml, transfer_frozen_en_to_sv.yaml
  data/raw/dev/SV/   Swedish dev files; data/MANIFEST.sha256
  reference/legacy/  original project's golden outputs (OOF predictions, metrics, clusters) with SHA256SUMS
  reference/results/ all result tables (below)
  notebooks/     01_data_overview, 02_selective_eda, 03_baselines, 04_error_analysis (.py and .ipynb pairs)
  tests/         unit/, integration/, parity/
  scripts/       extract_dev_features.py, make_report_assets.py (tables & figures into report/)
  report/        LaTeX paper source (main.tex, sections/, tables/, figures/, references.bib)
  docs/decisions/  ADRs 0001-0028
```

`reference/results/`: `comparison_dev_cv_seeds_42_100_2026.csv` (section 6.1-6.2); `sweep_layers_seeds_42_100_2026.csv`,
`sweep_layers_confirm_seeds_7_13_99.csv`, `sweep_svm_seeds_42_100_2026.csv`, `sweep_ensembles_seeds_42_100_2026.csv`,
`sweep_ensembles_confirm_seeds_7_13_99.csv`, `ensembles_pooled_six_seeds.csv` (6.3, 6.4, 7.1);
`finetune_multitask_seeds_42_100_2026.csv` (7.2); `fusion_preregistered_adr0025.csv` (7.3);
`lolo_unseen_word_summary.csv`, `lolo_cross_encoder_seed42_per_word.csv` (8.2);
`transfer_frozen_en_to_sv_adr0027.csv`, `transfer_frozen_per_word_auc_adr0027.csv` (8.3).
Comparison/sweep CSV columns: system, group, official_f1_mean, official_f1_sd, pooled_macro_f1, accuracy, note,
diff_vs_ref, diff_ci_low, diff_ci_high.

**Decision records** (`docs/decisions/`): 0001 tooling; 0002 naming; 0003 dependencies and extras; 0004 torch source;
0005 CLI; 0006 configuration; 0007 experiment tracking; 0008 feature cache; 0009 encoder loading; 0010 official
metric (with the multi-sense addendum); 0011 data in repo; 0012 splits; 0013 UI; 0014 notebooks; 0015 quality gates;
0016 legacy reference; 0017 honest reporting; 0018 in-project group k-fold; 0019 Colab runner scope; 0020 UI rebuilt
lean; 0021 frozen-feature sweeps; 0022 unseen-word generalisation; 0023 unseen-word negative result; 0024
pre-declared ensembles; 0025 pre-registered fusion; 0026 English-transfer pre-registration and repair log; 0027
frozen pair-classifier pre-registration and result; 0028 close evaluation gaps before the final paper.

**Commands** (run from this folder, after `uv sync --extra dev --extra notebooks`):
```bash
uv run semchange features                          # fill the per-usage feature cache
uv run semchange reproduce subtask2                # expect 0 disagreements, F1 0.7633
uv run semchange compare                           # baselines + ablations, 3 seeds
uv run semchange sweep layers|svm|ensembles        # sweeps
uv run semchange run configs/lolo_prior.yaml       # unseen-word protocol (also lolo_pair_lr.yaml)
uv run semchange colab smoke|reproduce             # GPU plumbing / reference on a Colab GPU
uv run semchange colab run configs/finetune_multitask.yaml --gpu T4
uv run semchange colab run configs/transfer_frozen_en_to_sv.yaml --gpu T4
uv run semchange ui --open-browser                 # offline workbench
uv run pytest ; uv run pytest -m "slow and network" # fast tests; parity (downloads the encoder)
uv run jupyter lab notebooks/                      # EDA, baselines, error analysis
```

---------------------------------------------------------------------------------------------------

## 15. Achievements (for the report's contribution list and the README's highlights)

**Correctness and reproducibility:** one installable package with CLI and bundled data/configs/reference results;
exact reproduction on CPU, GPU and from a clean wheel install; fold algorithm kept in-project so results cannot drift
with library versions; one metric implementation validated against the official evaluator with explicit multi-sense
gold handling; content-addressed feature cache (no stale vectors); no gold information in clustering; leakage-safe
grouped splits.
**Honest evidence:** identical splits/seeds everywhere; paired bootstrap intervals, exact tests and multiple-comparison
correction; three pre-registered experiments (ensembles, fusion, English transfer) with rules committed before results;
a failed run reported as invalid rather than hidden; every seen-word score reported with scope and as a 3-seed mean.
**Understanding:** measured why per-word heads cannot handle new words (word priors, within-word AUC near chance);
found that the English data can be joined to definitions (100% coverage) and that frozen features carry real
definition-matching signal there (AUC 0.72), with weak transfer to Swedish (0.574).
**Engineering:** four notebooks (EDA with the observation-interpretation-implication format, baselines, error
analysis); an interactive workbench (overview, senses and change, ablations, corpus explorer, live studio) with tests;
an optional Colab GPU runner hardened against real failures (readiness wait, transfer retries,
no silence limit, URL/token redaction, no credential handling); docstrings on every public symbol, enforced by
ruff; 90 fast tests plus 5 slow parity tests; 28 decision records.
**Practical lessons worth one paragraph in the report:** free-tier Colab can leave untracked VMs after a timed-out
provisioning call; heavy debugging jobs belong on the GPU, not on a small laptop (a local job once exhausted RAM).

---------------------------------------------------------------------------------------------------

## 16. Glossary

* **Usage:** one sentence with a marked target word occurrence (character offsets).
* **Seen / unseen words:** words with / without labelled training examples for a per-word head.
* **LOLO:** leave-one-lemma-out: every word is predicted by a model trained on the other nine.
* **Official F1:** per-word two-class macro F1 averaged over words (section 3.3).
* **Within-word AUC:** AUC computed inside each word then averaged; immune to class imbalance and thresholds.
* **Calibration:** choosing decision thresholds from inner out-of-fold scores (never from the test fold).
* **Pre-registration:** rules, sizes, seeds, metrics and adoption bars committed before results were seen.
* **Holm correction:** step-down multiple-comparison adjustment of p-values.
* **ADR:** architecture decision record in `docs/decisions/`.
* **Definition-conditioned matcher:** model whose input includes the word's definition, so it can score any word.
