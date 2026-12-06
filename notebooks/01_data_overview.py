# ---
# jupyter:
#   jupytext:
#     text_representation: {extension: .py, format_name: percent}
#   kernelspec: {display_name: Python 3, language: python, name: python3}
# ---

# %% [markdown]
# # 01 · Task and data overview
# SemEval-2027 Task 3 (Swedish development set). Every statistic below comes from
# `semchange.data`; the notebook only displays it.

# %%
# %load_ext autoreload
# %autoreload 2
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

if Path.cwd().name == "notebooks":  # run from the repo root
    os.chdir(Path.cwd().parent)

from semchange.data import stats
from semchange.data.load import load_definitions, load_sense_labels, load_training

sns.set_theme(style="whitegrid")
frame = load_training("data/raw/dev/SV")
definitions = load_definitions("data/raw/dev/SV")
senses = load_sense_labels("data/raw/dev/SV")

# %% [markdown]
# ## Task formulation (black box → white box)
# * **Input:** a Swedish sentence, a target word and its character span (`text[start:end]`),
#   plus a period label (1880–2023). Subtask 2 also gets one dictionary definition per word.
# * **Subtask 1a:** cluster each word's usages into senses (B-cubed F1; gold usages may carry
#   several senses). **1b:** rank words/period pairs by semantic change (Spearman of adjacent-period
#   Jensen–Shannon distances). **2:** decide whether a usage has the *defined* sense (two-class
#   macro F1 per word, averaged over words).

# %%
overview = stats.overview(frame)
overview

# %% [markdown]
# **Observation.** Ten target words, 1,983 usages. The share of positives ranges from 5.7%
# (`fröken`) to 94.6% (`exportera`).
# **Interpretation.** For most words the defined sense is rare (or, for `fru`/`exportera`, nearly
# universal), so a model can look good on accuracy by always guessing the majority.
# **Modeling implication.** The official metric averages macro-F1 *per word*, so minority-class
# recall matters equally for every word: use per-word models/thresholds and class weighting, and
# always compare against the word-wise majority baseline.

# %%
fig, ax = plt.subplots(figsize=(7, 3.5))
overview["positive_rate"].plot.barh(ax=ax, color="#4c72b0")
ax.axvline(0.5, color="grey", ls="--")
ax.set(
    title="Share of usages with the defined sense, by word", xlabel="Positive rate", ylabel="Word"
)
plt.show()

# %%
coverage = pd.read_csv("data/raw/dev/SV/usages_count.tsv", sep="\t", index_col=0)
fig, ax = plt.subplots(figsize=(9, 3.5))
sns.heatmap(coverage, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
ax.set(title="Usages per word and period", xlabel="Period", ylabel="Word")
plt.show()

# %% [markdown]
# **Observation.** Five words (`fru`, `fröken`, `herre`, `kvinna`, `motiv`) span all ten periods;
# the other five cover five periods each (`dumpa`, `exportera`, `förort` and `suga` only the modern
# ones, 2006–2023; `skär` only the early ones). Some cells are tiny (e.g. `fröken` has 4 usages in 2006–2007 and 2022–2023).
# **Interpretation.** Period-level statistics are noisy where counts are small, and the official
# Subtask 1b metric only scores adjacent pairs with at least 10 usages in each period.
# **Modeling implication.** Evaluate change prediction only where counts allow, and do not trust
# period-wise accuracy in sparse cells.

# %%
multi = senses.senses.map(len)
pd.Series(
    {
        "usages": len(senses),
        "single-sense": int((multi == 1).sum()),
        "two-sense": int((multi == 2).sum()),
        "three-sense": int((multi == 3).sum()),
    }
)

# %% [markdown]
# **Observation.** 262 of 1,983 gold usages (13%) carry two or three senses.
# **Interpretation.** The sense inventory is not a hard partition; a clustering system that
# assigns one cluster per usage can never reach perfect B-cubed recall on these rows.
# **Modeling implication.** Score Subtask 1a with the multi-sense-aware metric and read the
# ceiling accordingly.

# %%
stats.duplicate_summary(frame)

# %% [markdown]
# **Observation.** Only 20 usages sit in near-duplicate groups (largest group: 4).
# **Interpretation.** Leakage by repeated contexts is small but real; grouping keeps such rows in
# one cross-validation fold.
# **Modeling implication.** All splits are grouped by near-duplicate component (ADR 0012).

# %%
definitions
