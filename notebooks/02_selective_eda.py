# ---
# jupyter:
#   jupytext:
#     text_representation: {extension: .py, format_name: percent}
#   kernelspec: {display_name: Python 3, language: python, name: python3}
# ---

# %% [markdown]
# # 02 · Selective EDA (task-driven features)
# Five feature groups, each answering one question about the task. Format:
# **Observation → Interpretation → Modeling implication.** Figures are also written to one PDF
# (`reports/eda.pdf`, git-ignored) with self-explanatory titles and axis labels.

# %%
# %load_ext autoreload
# %autoreload 2
import os
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.decomposition import PCA

if Path.cwd().name == "notebooks":  # run from the repo root
    os.chdir(Path.cwd().parent)

from semchange.data import stats
from semchange.data.load import load_definitions, load_training
from semchange.features.extract import load_cached_layer_means
from semchange.features.pooling import CONTEXT, PoolingSpec, build_features

sns.set_theme(style="whitegrid")
Path("reports").mkdir(exist_ok=True)
pdf = PdfPages("reports/eda.pdf")
frame = load_training("data/raw/dev/SV")
definitions = load_definitions("data/raw/dev/SV")
LABELS = {0: "other sense", 1: "defined sense"}

# %% [markdown]
# ## 1 · Length and structure — is length a shortcut?

# %%
length = stats.text_length(frame)
length["sense"] = length.label.map(LABELS)
fig, ax = plt.subplots(figsize=(6, 3.5))
sns.violinplot(data=length, x="sense", y="tokens", cut=0, ax=ax)
ax.set(title="Sentence length by sense label", xlabel="Label", ylabel="Whitespace tokens")
pdf.savefig(fig)
length.groupby("sense")[["chars", "tokens"]].agg(["mean", "median"]).round(1)

# %% [markdown]
# **Observation.** Mean length is 178 vs 174 characters (median 156 vs 155) for the two labels.
# **Interpretation.** Length does not separate the senses, so it is unlikely to be a dataset shortcut.
# **Modeling implication.** No length feature is needed; truncating contexts to a ±160-character
# window around the target loses little.

# %% [markdown]
# ## 2 · Target position inside the sentence

# %%
pos = stats.target_position(frame).to_frame()
pos["sense"] = frame.label.map(LABELS)
fig, ax = plt.subplots(figsize=(6, 3.5))
sns.kdeplot(data=pos, x="relative_position", hue="sense", common_norm=False, ax=ax)
ax.set(title="Target position in sentence by label", xlabel="Relative position (0=start, 1=end)")
pdf.savefig(fig)
pos.groupby("sense").relative_position.mean().round(3)

# %% [markdown]
# **Observation.** The target sits slightly later in positive usages (0.51 vs 0.46 on average).
# **Interpretation.** A tiny effect, plausibly because senses prefer different syntactic frames.
# **Modeling implication.** Position is not worth a feature; contextual encoders see it implicitly.

# %% [markdown]
# ## 3 · Lexical overlap with the definition

# %%
overlap = stats.definition_overlap(frame, definitions).to_frame()
overlap["sense"] = frame.label.map(LABELS)
fig, ax = plt.subplots(figsize=(6, 3.5))
sns.boxplot(data=overlap, x="sense", y="definition_overlap", showfliers=False, ax=ax)
ax.set(
    title="Content-word overlap between usage and definition",
    xlabel="Label",
    ylabel="Jaccard overlap",
)
pdf.savefig(fig)
overlap.groupby("sense").definition_overlap.agg(["mean", "median"]).round(4)

# %% [markdown]
# **Observation.** Positives overlap with the definition about 1.7× more than negatives (0.0117 vs
# 0.0068 on average), but absolute overlap is tiny for both.
# **Interpretation.** Surface matching is a real but very weak cue: definitions are short and
# old orthography rarely matches modern definition words.
# **Modeling implication.** String-matching heuristics are a weak baseline; semantic encoders (and
# the TF-IDF classifier that picks up topical words) should do better — tested in notebook 03.

# %% [markdown]
# ## 4 · Time — does sense prevalence drift?

# %%
rates = stats.period_label_table(frame).pivot(
    index="word", columns="period_label", values="positive_rate"
)
fig, ax = plt.subplots(figsize=(9, 4))
sns.heatmap(rates, annot=True, fmt=".2f", cmap="viridis", ax=ax)
ax.set(title="Share of usages with the defined sense, by period", xlabel="Period", ylabel="Word")
pdf.savefig(fig)
rates.round(2)

# %% [markdown]
# **Observation.** Prevalence moves a lot within words: `herre` falls from 0.29 to 0.00, `motiv`
# peaks at 0.52 then drops to 0.07–0.13, `fröken` is ~0 in most periods.
# **Interpretation.** The defined sense changes frequency over time (this is semantic change),
# so period is informative about the label.
# **Modeling implication.** Period priors could help, but would not transfer to unseen periods;
# leave-one-period-out evaluation is needed to check any model that uses it.

# %% [markdown]
# ## 5 · Semantics — is the label visible in embedding space?

# %%
layer_means = load_cached_layer_means(frame)
fig, axes = plt.subplots(2, 5, figsize=(15, 5.5), sharex=False, sharey=False)
for ax, word in zip(axes.ravel(), sorted(frame.word.unique()), strict=True):
    idx = (frame.word == word).to_numpy()
    xy = PCA(2, random_state=0).fit_transform(build_features(layer_means, PoolingSpec())[idx])
    ax.scatter(*xy.T, c=frame.label[idx], cmap="coolwarm", s=8, alpha=0.7)
    ax.set_title(word)
fig.suptitle("PCA of frozen XLM-R target embeddings per word (red = defined sense)")
fig.supxlabel("PC 1")
fig.supylabel("PC 2")
pdf.savefig(fig)

# %%
from sklearn.metrics import silhouette_score

rows = {}
for name, spec in {
    "target sub-words": PoolingSpec(),
    "whole window": PoolingSpec(view=CONTEXT),
}.items():
    x = build_features(layer_means, spec)
    rows[name] = {
        w: silhouette_score(
            x[(frame.word == w).to_numpy()], frame.label[(frame.word == w)], metric="cosine"
        )
        for w in sorted(frame.word.unique())
    }
import pandas as pd

sil = pd.DataFrame(rows)
sil.loc["mean"] = sil.mean()
sil.round(3)

# %% [markdown]
# **Observation.** Label silhouette in the frozen space is small (mean 0.068 for target sub-words,
# 0.037 for the whole window); only `fru`, `motiv` and `förort` clearly exceed 0.09, `fröken` and
# `dumpa` are ~0 or negative.
# **Interpretation.** The defined sense is not a clean cluster of the raw embedding, and target
# pooling carries more sense information than averaging the whole window.
# **Modeling implication.** Use target sub-word pooling and a non-linear per-word classifier
# (polynomial kernel) rather than a distance rule; expect hard words (`fröken`, `dumpa`) to
# remain difficult.

# %%
pdf.close()
