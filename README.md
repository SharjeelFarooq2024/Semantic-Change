# semantic_change

SemEval-2027 Task 3 (Swedish): **sense discovery (1a)**, **semantic change (1b)** and
**target-sense classification (2)**, as one installable Python package.

* distribution `semeval-semchange` · import `semchange` · CLI `semchange`
* frozen XLM-R-base features, per-word classifiers, grouped nested cross-validation
* every number below is reproduced by code in this repo and checked against the original project

> All scores are **development-set cross-validation** results. No hidden-test score exists here.

## Results

| Task | Metric | Result | Protocol |
|---|---|---|---|
| 1a sense discovery | B-cubed F1 | **0.6694** | label-free clustering of all dev usages |
| 1b semantic change | Spearman ρ (adjacent-period JSD) | **0.4229** | 60 eligible period pairs (≥10 usages each) |
| 2 target-sense matching | official macro-F1, seed 42 | **0.7633** | 5 outer × 3 inner grouped folds |
| 2 target-sense matching | official macro-F1, mean ± SD of seeds 42/100/2026 | **0.7457 ± 0.0153** | same protocol |

An exploratory two-plus-one-view ensemble (`semchange sweep ensembles`) scores 0.7575 over six seeds
(+1.2 points, 8 of 10 words improve) but does not survive multiple-testing correction (Holm p = 0.076), so it is
reported as suggestive and the reference system stays the headline (ADR 0024).

A multi-task fine-tuned XLM-R (shared encoder, per-word heads; GPU) scores 0.7541 ± 0.0016 over the same
seeds: no better on average than the reference, but far more stable across seeds. A pre-registered majority
vote of SVM, ensemble and fine-tune (0.7537) also does not clear the corrected significance bar
(ADR 0025); no improvement in accuracy is claimed.

Subtask 2 baselines on the same splits (mean over three seeds): majority 0.454, definition retrieval
(the Assignment 2 proposal: BM25 0.458, dense 0.459, RRF hybrid 0.468), TF-IDF + logistic regression
0.653, TF-IDF + linear SVM 0.659, frozen XLM-R + per-word SVM (reference) 0.746. Every baseline is worse
after Holm correction; no single ablation is (closest: global threshold only, Holm p = 0.053). Full table
with ablations, sign-flip and Holm-corrected p-values: `reference/results/comparison_dev_cv_seeds_42_100_2026.csv`
(also shown in the workbench and in `notebooks/03_baselines`). Subtask 1 against label-free baselines
(`semchange subtask1`): one cluster per word scores a higher B-cubed F1 (0.756) but predicts no change;
random clusters with the same k score 0.517 / ρ 0.10. The seed-42 figure is the reference number reproduced
exactly (all 1,983 predictions identical to the original project); quote the three-seed mean when
claiming performance.

## Scope: seen words vs unseen words

The 0.7457 / 0.7633 Subtask 2 scores come from **per-word heads** (one SVM for each of the ten Swedish
words). They measure performance *on those words, held-out usages* (**in-vocabulary**). They say nothing
about new words or other languages, which is what a hidden test set contains, and per-word heads cannot
score such words at all.

For **unseen words** the project uses **word-agnostic** systems that take the word's definition as input
and are evaluated by **leave-one-lemma-out** (train on nine words, test on the tenth):

| System (LOLO, Swedish dev, official F1) | Result |
|---|---|
| global prior | 0.361 |
| frozen XLM-R pair features + shared logistic regression | 0.40–0.45 |
| fine-tuned XLM-R cross-encoder (1 seed) | 0.330 (learns word priors; within-word AUC ≈ chance) |
| English-trained frozen-feature matcher, zero-shot (3 seeds) | 0.39 official F1; mean within-word AUC 0.574, below the pre-registered 0.60 bar (ADR 0027) |

Unseen words are much harder than seen words: with one definition per word, nothing tested beats the prior by a meaningful margin (ADR 0023). A word-agnostic matcher needs data with several definitions per word, which the extra English dataset could provide. Subtask 1 clustering is
already word- and language-agnostic. An extra English dataset can be added for training or testing; it is
not bundled (see ADR 0022). Run `semchange run configs/lolo_*.yaml`; the fine-tuned system needs a GPU
(`semchange colab run configs/lolo_cross_encoder.yaml`).

## Install

Requires Python ≥ 3.11 and about 3 GB of disk for the encoder and CPU PyTorch.

```bash
# development (recommended): uv creates the environment from uv.lock
uv sync --extra dev --extra notebooks        # add --extra retrieval / --extra train as needed
uv run semchange --help

# or install a built wheel
uv build                                      # -> dist/*.whl
pip install dist/semeval_semchange-*.whl      # CPU PyTorch: add --index-url https://download.pytorch.org/whl/cpu
```

Extras: `retrieval` (BM25), `ui` (none beyond core), `notebooks` (Jupyter, plotting, UMAP),
`train` (PEFT/Accelerate for fine-tuning), `dev` (tests, lint, type check).

The pinned encoder (`FacebookAI/xlm-roberta-base`, revision `e73636d…`, file hashes verified) is
downloaded on first use into the Hugging Face cache (~1.1 GB). If downloads stall, set
`HF_HUB_DISABLE_XET=1`.

## Quickstart

```bash
uv run semchange features                  # fill the per-usage feature cache (CPU: ~1.5 min)
uv run semchange reproduce subtask2        # re-run the reference system, compare with the original
uv run semchange compare                   # all baselines + ablations, 3 seeds, paired bootstrap
uv run semchange ui --open-browser         # offline workbench on http://127.0.0.1:8765
uv run jupyter lab notebooks/              # EDA, baselines, error analysis
```

`reproduce subtask2` prints label agreement with the original predictions and the official F1
difference; expected output is 0 disagreements and a delta of 0.0.

### CLI

| Command | What it does |
|---|---|
| `semchange features` | download the pinned encoder, cache per-layer target/context states for each usage |
| `semchange run CONFIG` | run one YAML-configured experiment (`task: subtask2` or `lolo`) into a self-describing `runs/` folder |
| `semchange reproduce subtask2` | reference run + comparison with the saved original predictions |
| `semchange compare` | baselines (incl. definition retrieval) and ablations on identical splits and seeds, with Holm-corrected tests |
| `semchange subtask1` | Subtask 1 clustering plus label-free baselines (one cluster, singletons, random same-k) |
| `semchange analyze` | error analysis with pre-defined attributes, primary categories and seed stability |
| `semchange ui` | serve the workbench (reads bundled reference results; live studio loads the encoder) |
| `semchange colab run CONFIG` | run a config on a Colab GPU, copy the run folder back to `runs/` |
| `semchange colab reproduce` | the reference reproduction on a Colab GPU |
| `semchange colab smoke` | install the wheel on a GPU VM and run `semchange version` |
| `semchange version` | print the version |

Configs live in `configs/` (`frozen_svm.yaml` is the reference system) and are validated on load.
Each run folder holds `config.yaml`, `metrics.json`, `predictions.csv`, `env.json` and `git_sha.txt`.

## GPU runs on Colab (optional)

Requires the separate [`colab` CLI](https://pypi.org/project/google-colab-cli/) to be installed and
signed in (`uv tool install google-colab-cli`). This project stores and reads no credentials; sign-in
state stays in that tool's own per-user configuration.

```bash
uv run semchange colab smoke                      # plumbing check on a T4
uv run semchange colab reproduce --gpu T4         # reference run on the GPU
uv run semchange colab run configs/my.yaml --gpu A100
```

Each command builds the wheel, provisions a VM, uploads and installs the wheel (plus the config),
runs `semchange` remotely, copies the run folders back into `./runs/` and stops the VM (`--keep`
leaves it up, `--session NAME` reuses one). A T4 reproduces the reference result exactly (extraction:
8 s vs ~80 s on CPU). Free-tier GPUs are not guaranteed to be available.

## Method (reference system)

1. **Input:** sentence, target character span, period label. Context window ±160 characters.
2. **Features:** frozen XLM-R-base; mean of the target's sub-word states over layers 9–12 and 5–8,
   concatenated and L2-normalised (1,536 dimensions). Per-layer states are cached so layer sweeps are free.
3. **Subtask 2:** one standard-scaled polynomial SVM per word (`C=1`, degree 2, balanced classes);
   thresholds per word are fitted on *inner* out-of-fold scores (global grid + local candidates, 50% shrinkage).
4. **Subtask 1:** per word, average-linkage clustering on cosine distance; the cluster count is the
   silhouette maximum (no gold information); change = Jensen–Shannon distance between adjacent periods.
5. **Splits:** usages are grouped by near-duplicate text (token-set Jaccard ≥ 0.8) so duplicates never
   straddle train/test; folds are stratified by word × label.

## Repository layout

```
src/semchange/
  data/       loaders + validation, near-duplicate groups, leakage-safe splits, EDA statistics
  features/   pinned encoder, pooling recipes, content-addressed per-usage cache
  models/     per-word SVM, threshold calibration, classical baselines, clustering
  eval/       official metrics (checked against the vendored evaluator), CV protocols, bootstrap/sign-flip
  pipelines/  subtask1, subtask2, compare, reproduce, error analysis
  ui/         interactive workbench (server + static 5-tab explorer + live model)
  _vendor/    official evaluator, unmodified, with provenance
configs/  data/raw/dev/SV/  reference/  report/  notebooks/  scripts/  tests/  docs/decisions/
```

`reference/legacy/` holds the original project's golden outputs (with checksums) used by the parity tests
and the workbench. `report/` holds the LaTeX paper sources (`main.tex`, sections, generated tables and
figures via `scripts/make_report_assets.py`). `docs/decisions/` records every design decision (ADRs 0001–0028).

## Data and provenance

`data/raw/dev/SV/` is the Swedish development set of SemEval-2027 Task 3 (usages, definitions, sense and
binary labels) with checksums in `data/MANIFEST.sha256`. The official evaluator is vendored from
`ChangeIsKey/semeval2027-task3` at commit `0e69238` (see `src/semchange/_vendor/official/provenance.json`).
Check the shared-task terms before redistributing the data outside this project.

## Tests

```bash
uv run pytest                                       # fast tier (90 tests)
uv run pytest -m "slow and network"                 # reproduction parity (downloads the encoder once)
uv run pytest --nbmake notebooks/*.ipynb            # execute all notebooks
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

## Known limitations

* Ten words and ~2,000 usages: intervals are wide; differences under ~3 F1 points are not reliable.
* Reported numbers are development CV; the architecture was selected on this data.
* Subtask 2 needs labelled examples of every word it predicts (per-word heads); it is not zero-shot.
* Subtask 1 gold may carry several senses per usage; single-cluster predictions cannot reach full recall on them.
* Results are numerically identical across CPU runs; GPU runs may flip a few borderline predictions.
