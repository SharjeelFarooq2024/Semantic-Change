# 0028. Close evaluation gaps before the final paper

Status: accepted

## Context
An audit against the Assignment 3 brief found six gaps in the evaluation layer. The model code
itself was unaffected.

1. The definition-retrieval system proposed in Assignment 2 (BM25, dense, RRF) had been dropped,
   so the proposed-vs-final comparison the brief asks for could not be made.
2. Ablation and baseline intervals were not corrected for the nine or more comparisons made.
3. Subtask 1 had no trivial baselines. In the original project, one cluster per word scored a
   higher B-cubed F1 than the clustering.
4. The error analysis sliced only by word, period and length. The brief asks for categories
   defined in advance, tied to linguistic and annotation causes, and quantified.
5. `margin_examples` ranked "confidently wrong" usages by |score − 0.5|. Calibrated per-word
   thresholds range from about 0.41 to 0.53, so the ranking could pick the wrong usages.
6. The live studio trains on every dev usage. A dev sentence typed into it returns an in-sample
   answer with no warning.

## Decision
* `models/retrieval.py`: BM25 (k1 = 1.5, b = 0.75, statistics fitted on training usages only),
  frozen-XLM-R definition cosine, and RRF (k = 60) as heads under the same nested CV and
  calibration. Scores are percentile ranks within the word's training usages. E5 (Assignment 2's
  dense encoder) is replaced by the pinned XLM-R, so no new model is downloaded.
  `semchange compare` includes them by default (`--no-retrieval` turns them off).
* `compare.summarize` adds an exact sign-flip p-value, words-better count and Holm-adjusted p
  within each family (`group`).
* `pipelines/subtask1.baselines` and `semchange subtask1`: one cluster per word, singletons,
  and a random partition with the system's k (20 seeds). None of them uses gold labels.
* `pipelines/analyze`: eight pre-defined attributes, each with a hypothesis; risk ratio, Fisher
  test (Holm), within-word gap; one primary category per error in a fixed priority order;
  false-positive sense concentration; error by margin. Margins are measured from each row's own
  threshold (`row_thresholds`).
* `ui/live.training_match`: flags texts that are (near-)copies of dev usages, using the same
  Jaccard ≥ 0.8 rule as the CV grouping, and the studio shows the warning.

## Consequences
The reference system, its features, splits and calibration are unchanged; seed-42 parity still
holds. `reference/results/comparison_dev_cv_seeds_42_100_2026.csv` is regenerated with the new
columns and the retrieval rows. New tables: `subtask1_baselines.csv`, `error_attributes_seed42.csv`,
`error_primary_seed42.csv`.
