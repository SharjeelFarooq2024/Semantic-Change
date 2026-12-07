# ---
# jupyter:
#   jupytext:
#     text_representation: {extension: .py, format_name: percent}
#   kernelspec: {display_name: Python 3, language: python, name: python3}
# ---

# %% [markdown]
# # 04 · Error analysis of the reference system
# The error categories are fixed **before** any example is read: true/false positive/negative with
# respect to the *defined sense*, plus eight pre-defined attributes, each with a hypothesis
# (`analyze.ATTRIBUTES`). Effects are measured pooled (risk ratio, Fisher test, Holm-corrected) and
# **within words**, because word, era and class balance are confounded. Examples are selected
# automatically (largest distance from each row's own calibrated threshold), never hand-picked.

# %%
# %load_ext autoreload
# %autoreload 2
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

if Path.cwd().name == "notebooks":  # run from the repo root
    os.chdir(Path.cwd().parent)

from semchange.data.load import load_definitions, load_sense_labels, load_training
from semchange.eval.protocols import nested_cv
from semchange.features.extract import load_cached_layer_means
from semchange.features.pooling import PoolingSpec, build_features
from semchange.models.frozen_svm import WordSVM
from semchange.pipelines import analyze

sns.set_theme(style="whitegrid")
pd.set_option("display.max_colwidth", 160)
DATA = "data/raw/dev/SV"
frame = load_training(DATA)
definitions = load_definitions(DATA)
senses = frame[["word", "sentence_id"]].merge(
    load_sense_labels(DATA), on=["word", "sentence_id"], validate="one_to_one"
)["senses"]
features = build_features(load_cached_layer_means(frame), PoolingSpec())
result = nested_cv(frame, features, WordSVM, seed=42)
threshold = analyze.row_thresholds(result, frame["word"])
assert ((result.score >= threshold).astype(int) == result.prediction).all()
table = analyze.error_table(frame, result.prediction, result.score, definitions, threshold)
table = analyze.add_attributes(table, frame, senses.tolist())
print(
    f"official F1 {result.report['official_f1']:.4f}; errors {int(table.error.sum())} "
    f"(FP {(table.category == 'false_positive').sum()}, FN {(table.category == 'false_negative').sum()})"
)

# %% [markdown]
# ## By word

# %%
by_word = analyze.errors_by_word(table)
by_word.round(3)

# %%
fig, ax = plt.subplots(figsize=(8, 4))
by_word[["positive_recall", "negative_recall"]].plot.bar(ax=ax)
ax.set(title="Recall of each sense by word (seed 42, out-of-fold)", xlabel="Word", ylabel="Recall")
plt.show()

# %% [markdown]
# **Observation.** The weakest words by F1 are `herre` (0.585; recall of the defined sense only
# 0.25), `exportera` (0.67), `skär` (0.67) and `fru` (0.68). For `herre` and `fröken` the rare class
# is the *defined* sense; for `fru` and `exportera` it is the *other* sense (negative recall 0.35 and
# 0.25).
# **Interpretation.** Per-word macro F1 punishes failing on whichever class is rare, and with 8–30
# examples of it per word the classifier has little evidence; error rate alone hides this.
# **Modeling implication.** Gains should come from better rare-sense representations rather than
# from more thresholding.

# %% [markdown]
# ## Pre-defined attributes and their hypotheses

# %%
pd.DataFrame(
    [(k, d, h) for k, (d, h) in analyze.ATTRIBUTES.items()],
    columns=["attribute", "description", "hypothesis"],
)

# %%
effects = analyze.attribute_effects(table)
effects.drop(columns="hypothesis").round(3)

# %% [markdown]
# **Observation.** The minority label of each word is the strongest factor: 27.2% error vs 7.7%
# (risk ratio 3.5), and the gap holds within all ten words (+26.9 points). Usages annotated with the
# target sense *and* another sense are missed far more often (24.3% vs 9.9%; +15.6 points within the
# five words that have enough of them). Pre-1916 usages err twice as often (16.4% vs 8.0%), and the
# effect survives within the five words attested in both eras (+12.4). OCR-garbled text is **not**
# more error-prone (8.7% vs 11.5%; Holm p 0.72), nor are inflected forms or near-duplicates.
# **Interpretation.** Errors follow rare classes, mixed annotation and older language and senses,
# not character-level noise: the sub-word encoder copes with OCR, the historical difficulty is semantic.
# **Modeling implication.** More training signal for rare senses and soft labels for mixed-sense
# usages are more promising than OCR correction.

# %% [markdown]
# ## One primary category per error
# Fixed priority order: mixed-sense usage → OCR-noisy text → minority-label miss → the rest
# (neighbouring-sense confusion / other).

# %%
analyze.primary_categories(table).round(3)

# %%
analyze.false_positive_senses(table).round(2)

# %% [markdown]
# **Observation.** Of 223 errors (141 FP, 82 FN), half (113) are false positives explained by
# none of the other categories; mixed-sense usages account for 45 (all false negatives), minority-label
# misses for 54 and OCR-noisy text for 11. False positives concentrate on one non-target sense:
# all of `dumpa`'s, 95% of `kvinna`'s and 83% of `exportera`'s come from a single neighbouring sense.
# **Interpretation.** The dominant failure is confusing the defined sense with a specific neighbour.
# **Modeling implication.** Contrastive training against that neighbour (hard negatives from Subtask 1
# senses) targets the largest error class directly.

# %% [markdown]
# ## Confidence: distance from the calibrated threshold

# %%
by_margin = analyze.error_rate_by_margin(table)
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(by_margin["margin"].astype(str), by_margin["error_rate"])
ax.set(title="Error rate by |score − threshold|", xlabel="|score − threshold|", ylabel="Error rate")
plt.show()
by_margin.round(3)

# %% [markdown]
# ## Stability across split seeds

# %%
wrong = np.zeros(len(frame), dtype=int)
for seed in (42, 100, 2026):
    run = result if seed == 42 else nested_cv(frame, features, WordSVM, seed=seed)
    wrong += (run.prediction != frame["label"].to_numpy()).astype(int)
pd.Series(wrong).value_counts().sort_index().rename("usages wrong under k of 3 seeds")

# %% [markdown]
# **Observation.** 37% of usages within 0.05 of their threshold are wrong, against 3% of those
# more than 0.2 away. Across seeds, 1,653 usages are never wrong, 179 are wrong under one or two
# seeds and 151 under all three.
# **Interpretation.** The score margin is a usable confidence signal; about 150 usages are systematic
# errors that re-partitioning does not fix and are candidates for annotation review.

# %% [markdown]
# ## By period, length and definition overlap

# %%
analyze.error_rate_by(table, "period_label").round(3)

# %%
analyze.error_rate_by(table, "chars", bins=4).round(3)

# %%
analyze.error_rate_by(table, "has_definition_overlap").round(3)

# %% [markdown]
# **Observation.** Error falls from 22% in 1880–1883 to 6–10% in the modern periods; it is slightly
# higher for the longest quartile of sentences. Definition overlap is zero for most usages, so it is
# analysed as a yes/no slice.
# **Interpretation.** Period and sense prevalence are confounded here; the within-word comparison
# above is the fairer test of an era effect.

# %% [markdown]
# ## Confidently wrong examples (largest distance from the row's own threshold)

# %%
analyze.margin_examples(table, "false_negative", 5)

# %%
analyze.margin_examples(table, "false_positive", 5)

# %% [markdown]
# Read these against the word's definition: wrong-with-high-confidence cases are candidates for
# annotation ambiguity or label noise and should be reviewed by an annotator before drawing
# linguistic conclusions.
