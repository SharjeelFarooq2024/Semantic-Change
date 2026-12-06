# ---
# jupyter:
#   jupytext:
#     text_representation: {extension: .py, format_name: percent}
#   kernelspec: {display_name: Python 3, language: python, name: python3}
# ---

# %% [markdown]
# # 03 · Baselines and ablations
# Reads the committed comparison table (`reference/results/…csv`, produced by
# `semchange compare` on identical grouped splits, seeds 42/100/2026). Re-run the command to
# regenerate it.

# %%
# %load_ext autoreload
# %autoreload 2
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

if Path.cwd().name == "notebooks":  # run from the repo root
    os.chdir(Path.cwd().parent)

table = pd.read_csv("reference/results/comparison_dev_cv_seeds_42_100_2026.csv")
table[
    ["system", "group", "official_f1_mean", "official_f1_sd", "pooled_macro_f1", "accuracy"]
].round(4)

# %%
order = table.sort_values("official_f1_mean")
colors = order.group.map({"baseline": "#8c8c8c", "reference": "#c44e52", "ablation": "#4c72b0"})
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(order.system, order.official_f1_mean, xerr=order.official_f1_sd, color=colors)
ax.set(
    title="Official F1 (mean ± SD over 3 seeds, grouped dev CV)",
    xlabel="Official F1",
    ylabel="System",
)
ax.set_xlim(0.4, 0.8)
plt.show()

# %% [markdown]
# **Observation.** Majority 0.454 → TF-IDF 0.65–0.66 → frozen XLM-R reference 0.746 ± 0.015.
# **Interpretation.** Pooled accuracy for the majority rule is already 0.82 while its official F1
# is 0.45: the metric exposes minority-class failure. Contextual embeddings add ~9 F1 points over
# the best classical baseline.
# **Modeling implication.** Report the per-word official F1 and the pooled scores together.

# %%
abl = table[table.group == "ablation"][
    ["system", "official_f1_mean", "diff_vs_ref", "diff_ci_low", "diff_ci_high", "note"]
].round(4)
abl["ci_excludes_zero"] = (abl.diff_ci_low > 0) | (abl.diff_ci_high < 0)
abl.sort_values("diff_vs_ref")

# %% [markdown]
# **Observation.** Only three ablations have a paired-bootstrap interval (over the 10 words) that
# excludes zero: global-threshold-only (−0.020), no calibration (−0.032) and middle-layers-only
# (−0.015). The others (no scaling, linear kernel, no class weights, context pooling, upper-only,
# local-only thresholds) move the mean by ≤0.03 with intervals that include zero.
# **Interpretation.** Threshold calibration is the component with the clearest contribution; the
# remaining design choices are not distinguishable from noise with ten words and three seeds.
# **Modeling implication.** Do not claim superiority from small differences; the intervals condition
# on the same out-of-fold predictions and do not capture re-training variance.
