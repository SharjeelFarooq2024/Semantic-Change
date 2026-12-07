"""Command-line entry point (`semchange`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from semchange import __version__

app = typer.Typer(help="SemEval-2027 Task 3 (Swedish) toolkit.", no_args_is_help=True)
reproduce_app = typer.Typer(help="Reproduce reference results and compare with the original run.")
app.add_typer(reproduce_app, name="reproduce")
colab_app = typer.Typer(help="Run commands on a Colab GPU (needs the separate `colab` CLI).")
app.add_typer(colab_app, name="colab")


@app.callback()
def main() -> None:
    """SemEval-2027 Task 3 (Swedish) toolkit."""


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


@app.command()
def run(
    config: Annotated[Path, typer.Argument(help="YAML experiment config (see configs/).")],
    runs_root: Annotated[Path | None, typer.Option(help="Where run folders are written.")] = None,
) -> None:
    """Run one configured experiment (task: subtask2, lolo, finetune or transfer) into a self-describing run folder."""
    import yaml

    from semchange.paths import config_path

    task = yaml.safe_load(config_path(config).read_text(encoding="utf-8")).get("task", "subtask2")
    if task == "lolo":
        from semchange.config import load_lolo_config
        from semchange.pipelines import lolo as lolo_pipeline

        folder = lolo_pipeline.run(load_lolo_config(config), runs_root)
        key, label = "official_f1_mean", "LOLO official F1 mean"
    elif task == "transfer":
        from semchange.config import load_transfer_config
        from semchange.pipelines import transfer as transfer_pipeline

        folder = transfer_pipeline.run(load_transfer_config(config), runs_root)
        key, label = "mean_within_word_auc_mean", "Swedish mean within-word AUC"
    elif task == "finetune":
        from semchange.config import load_finetune_config
        from semchange.pipelines import finetune as finetune_pipeline

        folder = finetune_pipeline.run(load_finetune_config(config), runs_root)
        key, label = "official_f1_mean", "fine-tuned official F1 mean"
    elif task == "subtask2":
        from semchange.config import load_config
        from semchange.pipelines import subtask2

        folder = subtask2.run(load_config(config), runs_root)
        key, label = "official_f1_mean", "official F1 mean"
    else:
        raise typer.BadParameter(
            f"Unknown task {task!r}; expected subtask2, lolo, finetune or transfer"
        )
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    value = metrics.get(key)
    typer.echo(
        f"{folder}\n{label}: {value:.4f}"
        if value is not None
        else f"{folder}\n{json.dumps(metrics)}"
    )


@app.command()
def lolo(
    config: Annotated[Path, typer.Argument(help="YAML config with task: lolo.")],
    runs_root: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Leave-one-lemma-out evaluation of a word-agnostic system (unseen-word generalisation)."""
    from semchange.config import load_lolo_config
    from semchange.pipelines import lolo as lolo_pipeline

    folder = lolo_pipeline.run(load_lolo_config(config), runs_root)
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    typer.echo(f"{folder}\nLOLO official F1 mean: {metrics['official_f1_mean']:.4f}")


@reproduce_app.command("subtask2")
def reproduce_subtask2(
    config: Annotated[Path, typer.Option(help="Config to run.")] = Path("configs/frozen_svm.yaml"),
    runs_root: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Run the reference system (seed 42) and compare with the original predictions."""
    import pandas as pd

    from semchange.config import load_config
    from semchange.pipelines import reproduce, subtask2

    folder = subtask2.run(load_config(config), runs_root)
    report = reproduce.compare_subtask2(pd.read_csv(folder / "predictions.csv"))
    (folder / "reproduction.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    typer.echo(json.dumps(report, indent=2))


@app.command()
def compare(
    config: Annotated[Path, typer.Option(help="Reference config.")] = Path(
        "configs/frozen_svm.yaml"
    ),
    seeds: Annotated[str, typer.Option(help="Comma-separated seeds.")] = "42,100,2026",
    jobs: Annotated[int, typer.Option(help="Parallel workers (-1 = all cores).")] = -1,
    retrieval: Annotated[
        bool, typer.Option(help="Include the definition-retrieval baselines (BM25/dense/RRF).")
    ] = True,
    runs_root: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Run all comparison systems and ablations on identical splits and seeds."""
    import numpy as np

    from semchange.config import load_config
    from semchange.data.load import load_definitions, load_training
    from semchange.features.encoder import load_encoder
    from semchange.features.extract import extract_layer_means
    from semchange.models.frozen_svm import SVMParams
    from semchange.paths import resolve_data_dir
    from semchange.pipelines import compare as cmp
    from semchange.runs import new_run

    cfg = load_config(config)
    seed_tuple = tuple(int(s) for s in seeds.split(","))
    data = resolve_data_dir(cfg.data_dir)
    frame = load_training(data)
    encoder = load_encoder(cfg.device)
    layer_means = extract_layer_means(
        frame,
        encoder,
        radius=cfg.pooling.radius,
        max_length=cfg.pooling.max_length,
        batch_size=cfg.batch_size,
    )
    inputs = None
    if retrieval:
        from semchange.features.definitions import definition_features
        from semchange.features.pooling import PoolingSpec, build_features

        definitions = load_definitions(data)
        vectors = definition_features(definitions, encoder)
        usage = build_features(layer_means, PoolingSpec())
        cosine = (usage * np.stack([vectors[w] for w in frame["word"]])).sum(axis=1)
        inputs = cmp.RetrievalInputs(
            dict(zip(definitions.word, definitions.definition, strict=True)), cosine
        )
    variants = cmp.default_variants(SVMParams(**cfg.svm.model_dump()), frame, inputs)
    results = cmp.run_comparison(frame, layer_means, variants, seed_tuple, jobs)
    table = cmp.summarize(frame, variants, results, seed_tuple)
    folder = new_run("compare", cfg, runs_root)
    table.to_csv(folder / "comparison.csv", index=False)
    preds = frame[["word", "sentence_id", "label"]].copy()
    for (name, seed), r in results.items():
        preds[f"{name}@{seed}"] = r.prediction
    preds.to_csv(folder / "predictions.csv", index=False)
    per_word = frame[["word"]].drop_duplicates().set_index("word")
    for name in sorted({n for n, _ in results}):
        per_word[name] = cmp.seed_mean_per_word(frame, results, name, seed_tuple)
    per_word.to_csv(folder / "per_word_f1.csv")
    typer.echo(f"{folder}\n{table.round(4).to_string(index=False)}")


@app.command()
def analyze(
    config: Annotated[Path, typer.Option(help="Reference config.")] = Path(
        "configs/frozen_svm.yaml"
    ),
    seeds: Annotated[
        str, typer.Option(help="Seeds; the first is analysed in depth.")
    ] = "42,100,2026",
    runs_root: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Error analysis of the reference system with pre-defined attributes (cached features)."""
    import numpy as np

    from semchange.config import load_config
    from semchange.data.load import load_definitions, load_sense_labels, load_training
    from semchange.eval.protocols import nested_cv
    from semchange.features.extract import load_cached_layer_means
    from semchange.features.pooling import build_features
    from semchange.models.frozen_svm import SVMParams, WordSVM
    from semchange.paths import resolve_data_dir
    from semchange.pipelines import analyze as an
    from semchange.pipelines.subtask2 import pooling_spec
    from semchange.runs import new_run

    cfg = load_config(config)
    seed_list = [int(s) for s in seeds.split(",")]
    data = resolve_data_dir(cfg.data_dir)
    frame = load_training(data)
    senses = frame[["word", "sentence_id"]].merge(
        load_sense_labels(data), on=["word", "sentence_id"], validate="one_to_one"
    )["senses"]
    layer_means = load_cached_layer_means(
        frame, radius=cfg.pooling.radius, max_length=cfg.pooling.max_length
    )
    features = build_features(layer_means, pooling_spec(cfg))
    svm = SVMParams(**cfg.svm.model_dump())
    runs = {s: nested_cv(frame, features, lambda: WordSVM(svm), seed=s) for s in seed_list}
    main = runs[seed_list[0]]
    threshold = an.row_thresholds(main, frame["word"])
    if not ((main.score >= threshold).astype(int) == main.prediction).all():
        raise AssertionError("Row thresholds do not reproduce the predictions")
    table = an.error_table(frame, main.prediction, main.score, load_definitions(data), threshold)
    table = an.add_attributes(table, frame, senses.tolist())
    wrong = sum((r.prediction != frame["label"].to_numpy()).astype(int) for r in runs.values())
    folder = new_run("analyze", cfg, runs_root)
    tag = f"seed{seed_list[0]}"
    an.attribute_effects(table).to_csv(folder / f"error_attributes_{tag}.csv", index=False)
    an.primary_categories(table).to_csv(folder / f"error_primary_{tag}.csv")
    an.false_positive_senses(table).to_csv(folder / f"error_fp_senses_{tag}.csv", index=False)
    an.error_rate_by_margin(table).astype({"margin": str}).to_csv(
        folder / f"error_by_margin_{tag}.csv", index=False
    )
    an.errors_by_word(table).to_csv(folder / f"error_by_word_{tag}.csv")
    an.error_rate_by(table, "period_label").to_csv(
        folder / f"error_by_period_{tag}.csv", index=False
    )
    import pandas as pd

    examples = pd.concat(
        [
            an.margin_examples(table, c, 3).assign(category=c)
            for c in ("false_positive", "false_negative")
        ]
    )
    examples.to_csv(folder / f"error_examples_{tag}.csv")
    stability = np.bincount(wrong, minlength=len(seed_list) + 1)
    (folder / "seed_stability.json").write_text(
        json.dumps(
            {f"wrong_in_{k}_of_{len(seed_list)}_seeds": int(v) for k, v in enumerate(stability)},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    cols = [
        "attribute",
        "usages",
        "error_rate",
        "error_rate_rest",
        "risk_ratio",
        "holm_p",
        "within_word_gap",
    ]
    typer.echo(f"{folder}\n{an.attribute_effects(table)[cols].round(3).to_string(index=False)}")
    typer.echo(an.primary_categories(table).round(3).to_string())


@app.command()
def subtask1(
    config: Annotated[Path, typer.Option(help="Reference config.")] = Path(
        "configs/frozen_svm.yaml"
    ),
    n_random: Annotated[int, typer.Option(help="Seeds for the random-partition baseline.")] = 20,
    runs_root: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Subtask 1a/1b: silhouette clustering plus label-free trivial baselines (cached features)."""
    from semchange.config import load_config
    from semchange.features.extract import load_cached_layer_means
    from semchange.features.pooling import build_features
    from semchange.models.clustering import discover_senses
    from semchange.paths import resolve_data_dir
    from semchange.pipelines import subtask1 as st1
    from semchange.pipelines.subtask2 import pooling_spec
    from semchange.runs import new_run

    cfg = load_config(config)
    data = str(resolve_data_dir(cfg.data_dir))
    usages, gold = st1.load_gold(data)
    layer_means = load_cached_layer_means(
        usages, radius=cfg.pooling.radius, max_length=cfg.pooling.max_length
    )
    clusters, _ = discover_senses(usages, build_features(layer_means, pooling_spec(cfg)))
    table = st1.baselines(gold, clusters, n_random)
    folder = new_run("subtask1", cfg, runs_root)
    table.to_csv(folder / "subtask1_baselines.csv", index=False)
    gold[["word", "sentence_id", "period_label"]].assign(cluster=clusters).to_csv(
        folder / "clusters.csv", index=False
    )
    typer.echo(f"{folder}\n{table.round(4).to_string(index=False)}")


@app.command()
def features(
    data_dir: Annotated[Path, typer.Option(help="Directory with usages.jsonl.")] = Path(
        "data/raw/dev/SV"
    ),
    batch_size: Annotated[int, typer.Option()] = 8,
    device: Annotated[str | None, typer.Option(help="cpu / cuda (default: auto).")] = None,
) -> None:
    """Download the pinned encoder if needed and fill the per-usage feature cache."""
    from semchange.data.load import load_usages
    from semchange.features.encoder import load_encoder
    from semchange.features.extract import extract_layer_means
    from semchange.paths import resolve_data_dir

    frame = load_usages(resolve_data_dir(data_dir))
    out = extract_layer_means(frame, load_encoder(device), batch_size=batch_size)
    typer.echo(f"cached features for {len(frame)} usages, array shape {out.shape}")


@app.command()
def ui(
    host: Annotated[
        str, typer.Option(help="Interface to bind (default: local only).")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8765,
    open_browser: Annotated[bool, typer.Option("--open-browser")] = False,
) -> None:
    """Serve the SemEval-SV workbench (reads reference results; works offline)."""
    from semchange.ui.server import serve

    serve(host, port, open_browser)


def _colab_execute(
    args: list[str],
    gpu: str,
    keep: bool,
    session: str | None,
    uploads: dict[Path, str] | None = None,
) -> None:
    from semchange.colab.runner import ColabRunner

    code, folder = ColabRunner(gpu=gpu, keep=keep, session=session).execute(args, uploads=uploads)
    typer.echo(f"remote exit code {code}; run folders copied to {folder}")
    raise typer.Exit(code)


@colab_app.command("run")
def colab_run(
    config: Annotated[Path, typer.Argument(help="Local YAML config to run remotely.")],
    gpu: Annotated[str, typer.Option(help="T4, L4, G4, A100 or H100.")] = "T4",
    keep: Annotated[bool, typer.Option(help="Keep the VM after the job.")] = False,
    session: Annotated[str | None, typer.Option(help="Reuse an existing session.")] = None,
) -> None:
    """Run `semchange run CONFIG` on a Colab GPU and copy the run folder back into ./runs."""
    remote = "/content/config.yaml"
    _colab_execute(["run", remote], gpu, keep, session, {config: remote})


@colab_app.command("reproduce")
def colab_reproduce(
    gpu: Annotated[str, typer.Option()] = "T4",
    keep: Annotated[bool, typer.Option()] = False,
    session: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Run `semchange reproduce subtask2` on a Colab GPU (bundled config and data)."""
    _colab_execute(["reproduce", "subtask2"], gpu, keep, session)


@colab_app.command("smoke")
def colab_smoke(
    gpu: Annotated[str, typer.Option()] = "T4",
    session: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Install the wheel on a GPU VM and run `semchange version` (checks the whole plumbing)."""
    _colab_execute(["version"], gpu, False, session)


@app.command()
def sweep(
    kind: Annotated[str, typer.Argument(help="layers | svm")],
    seeds: Annotated[str, typer.Option(help="Comma-separated seeds.")] = "42,100,2026",
    config: Annotated[Path, typer.Option(help="Reference config.")] = Path(
        "configs/frozen_svm.yaml"
    ),
    jobs: Annotated[int, typer.Option()] = -1,
    runs_root: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Sweep layer groups or SVM settings (uses the cached features; no encoder needed)."""
    from semchange.config import load_config
    from semchange.data.load import load_training
    from semchange.features.extract import load_cached_layer_means
    from semchange.models.frozen_svm import SVMParams
    from semchange.paths import resolve_data_dir
    from semchange.pipelines import compare as cmp
    from semchange.pipelines.sweep import KINDS
    from semchange.runs import new_run

    if kind not in KINDS:
        raise typer.BadParameter(f"kind must be one of {sorted(KINDS)}")
    cfg = load_config(config)
    seed_tuple = tuple(int(s) for s in seeds.split(","))
    frame = load_training(resolve_data_dir(cfg.data_dir))
    layer_means = load_cached_layer_means(
        frame, radius=cfg.pooling.radius, max_length=cfg.pooling.max_length
    )
    variants = KINDS[kind](SVMParams(**cfg.svm.model_dump()))
    results = cmp.run_comparison(frame, layer_means, variants, seed_tuple, jobs)
    table = cmp.summarize(frame, variants, results, seed_tuple)
    folder = new_run(f"sweep-{kind}", cfg, runs_root)
    table.to_csv(folder / "sweep.csv", index=False)
    preds = frame[["word", "sentence_id", "label"]].copy()
    for (name, seed), r in results.items():
        preds[f"{name}@{seed}"] = r.prediction
    preds.to_csv(folder / "predictions.csv", index=False)
    cols = [
        "system",
        "official_f1_mean",
        "official_f1_sd",
        "diff_vs_ref",
        "diff_ci_low",
        "diff_ci_high",
    ]
    typer.echo(f"{folder}\n{table[cols].round(4).to_string(index=False)}")


@app.command()
def fuse(
    sweep_run: Annotated[
        Path, typer.Argument(help="Sweep run folder (ensembles) with predictions.csv.")
    ],
    finetune_runs: Annotated[list[Path], typer.Argument(help="Fine-tune run folder(s).")],
    seeds: Annotated[str, typer.Option()] = "42,100,2026",
    family_size: Annotated[int, typer.Option(help="Holm family size (ADR 0025: 5).")] = 5,
) -> None:
    """Majority-vote fusion of SVM, ensemble and fine-tuned model vs the reference (ADR 0025)."""
    import numpy as np
    import pandas as pd

    from semchange.data.load import load_training
    from semchange.paths import data_dir
    from semchange.pipelines import fusion

    seed_list = [int(s) for s in seeds.split(",")]
    frame = load_training(data_dir())
    sweep = pd.read_csv(sweep_run / "predictions.csv")
    ft_frames = [pd.read_csv(p / "predictions.csv") for p in finetune_runs]
    key = ["word", "sentence_id"]

    def aligned(table: pd.DataFrame, column: str) -> np.ndarray:
        return (
            frame[key]
            .merge(table[[*key, column]], on=key, validate="one_to_one")[column]
            .to_numpy()
        )

    def ft_pred(seed: int) -> np.ndarray:
        for t in ft_frames:
            if f"prediction_seed{seed}" in t:
                return aligned(t, f"prediction_seed{seed}")
        raise typer.BadParameter(f"No fine-tune predictions for seed {seed}")

    ref = {s: aligned(sweep, f"frozen_svm@{s}") for s in seed_list}
    ens = {s: aligned(sweep, f"ens_ref_last2_split@{s}") for s in seed_list}
    ft = {s: ft_pred(s) for s in seed_list}
    vote = {s: fusion.majority_vote([ref[s], ens[s], ft[s]]) for s in seed_list}
    table = fusion.evaluate(
        frame,
        ref,
        {"ens_ref_last2_split": ens, "finetune_multitask": ft, "vote_svm_ens_ft": vote},
        family_size,
    )
    typer.echo(table.round(4).to_string(index=False))
