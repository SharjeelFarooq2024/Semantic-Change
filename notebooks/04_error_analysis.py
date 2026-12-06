# ---
# jupyter:
#   jupytext:
#     text_representation: {extension: .py, format_name: percent}
#   kernelspec: {display_name: Python 3, language: python, name: python3}
# ---

# %% [markdown]
# # 04 · Error analysis of the reference system
# Categories are fixed in advance: true/false positive/negative with respect to the *defined
# sense*, sliced by word, period, sentence length and definition overlap.

# %%
# %load_ext autoreload
# %autoreload 2
import os
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

if Path.cwd().name == "notebooks":  # run from the repo root
    os.chdir(Path.cwd().parent)

from semchange.data.load import load_definitions, load_training
from semchange.eval.protocols import nested_cv
from semchange.features.extract import load_cached_layer_means
from semchange.features.pooling import PoolingSpec, build_features
from semchange.models.frozen_svm import WordSVM
from semchange.pipelines import analyze

sns.set_theme(style="whitegrid")
frame = load_training("data/raw/dev/SV")
definitions = load_definitions("data/raw/dev/SV")
features = build_features(load_cached_layer_means(frame), PoolingSpec())
result = nested_cv(frame, features, WordSVM, seed=42)
table = analyze.error_table(frame, result.prediction, result.score, definitions)
round(result.report["official_f1"], 4)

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
# 0.25). Raw error rate is highest for `skär` (0.28), `dumpa` (0.25) and `förort` (0.17), which are
# the less imbalanced words.
# **Interpretation.** Per-word macro F1 punishes failing on whichever class is rare, and with 8–30
# examples of it per word the classifier has little evidence; error rate alone hides this.
# **Modeling implication.** Gains should come from better rare-sense representations (fine-tuning,
# using the definition) rather than from more thresholding.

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
# higher for the longest quartile of sentences (14% vs 9–12%). Definition overlap is zero for most
# usages, so it is analysed as a yes/no slice.
# **Interpretation.** Early-period text uses older orthography and OCR noise, which hurts a model
# pre-trained mostly on modern Swedish; the length effect is small. Period and sense prevalence are
# confounded here.
# **Modeling implication.** Treat slice differences as descriptive, not causal; sparse slices are
# unreliable.

# %% [markdown]
# ## Confidently wrong examples

# %%
analyze.margin_examples(table, "false_negative", 5)

# %%
analyze.margin_examples(table, "false_positive", 5)

# %% [markdown]
# Read these against the word's definition: wrong-with-high-confidence cases are candidates for
# annotation ambiguity or label noise and should be reviewed by an annotator before drawing
# linguistic conclusions.
