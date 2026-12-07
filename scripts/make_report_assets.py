"""Build every table and figure of the LaTeX report from ``reference/results/*.csv``.

No model is run here, so the report can be rebuilt without the encoder:

    uv run python scripts/make_report_assets.py

Outputs go to ``report/tables/*.tex`` and ``report/figures/*.pdf``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "reference" / "results"
TAB = ROOT / "report" / "tables"
FIG = ROOT / "report" / "figures"
COMPARISON = RES / "comparison_dev_cv_seeds_42_100_2026.csv"

# Colour-blind-safe reference palette; grey for trivial systems, text in neutral inks.
BLUE, ORANGE, AQUA, YELLOW, GREY, INK, INK2 = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#9c9c9c",
    "#191919",
    "#666666",
)
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)

LABELS = {
    "majority": "Per-word majority",
    "tfidf_logreg": "TF-IDF + LR (per word)",
    "tfidf_linear_svm": "TF-IDF + linear SVM (per word)",
    "retrieval_bm25": "BM25 definition retrieval",
    "retrieval_dense": "Dense (XLM-R cosine) retrieval",
    "retrieval_rrf": "RRF hybrid retrieval (Asg.\\ 2)",
    "frozen_svm": "XLM-R + per-word poly SVM (ref.)",
    "abl_upper_only": "Layers 9--12 only",
    "abl_middle_only": "Layers 5--8 only",
    "abl_context_pooling": "Whole-window pooling",
    "abl_no_scaling": "No feature scaling",
    "abl_linear_kernel": "Linear kernel",
    "abl_no_class_weight": "No class weights",
    "abl_global_threshold": "Global threshold only",
    "abl_local_threshold": "Per-word threshold only",
    "abl_fixed_threshold": "No calibration (0.5)",
}


def plain(label: str) -> str:
    """Turn a LaTeX table label into plain text for matplotlib."""
    return label.replace("--", "–").replace("\\ ", " ").replace("\\", "")


def esc(text: object) -> str:
    """Escape LaTeX special characters in plain text cells."""
    s = str(text)
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def fmt_p(p: float) -> str:
    """Format a p-value for a table."""
    if pd.isna(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def write(name: str, lines: list[str]) -> None:
    """Write one LaTeX tabular file."""
    (TAB / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def comparison_tables(cmp: pd.DataFrame) -> None:
    """Main systems table and ablation table from the comparison CSV."""
    head = [
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"System & Official F1 & SD & Pooled F1 & Acc. & $\Delta$ vs.\ ref. [95\% CI] & Words $>$ ref. & Holm $p$ \\",
        r"\midrule",
    ]

    def row(r: pd.Series) -> str:
        name = LABELS.get(r.system, esc(r.system))
        if r.system == "frozen_svm":
            name = r"\textbf{" + name + "}"
            delta, better, holm = "--", "--", "--"
        else:
            delta = f"{r.diff_vs_ref:+.4f} [{r.diff_ci_low:+.4f}, {r.diff_ci_high:+.4f}]"
            better = (
                f"{int(r.words_better)}/10"
                if "words_better" in r and pd.notna(r.words_better)
                else "--"
            )
            holm = fmt_p(r.get("holm_p", np.nan))
        return (
            f"{name} & {r.official_f1_mean:.4f} & {r.official_f1_sd:.4f} & {r.pooled_macro_f1:.4f} & "
            f"{r.accuracy:.4f} & {delta} & {better} & {holm} \\\\"
        )

    main = cmp[cmp.group.isin(["baseline", "reference"])].sort_values("official_f1_mean")
    write(
        "systems.tex",
        [*head, *[row(r) for _, r in main.iterrows()], r"\bottomrule", r"\end{tabular}"],
    )
    abl = pd.concat([cmp[cmp.group == "reference"], cmp[cmp.group == "ablation"]])
    write(
        "ablations.tex",
        [*head, *[row(r) for _, r in abl.iterrows()], r"\bottomrule", r"\end{tabular}"],
    )


def fig_systems(cmp: pd.DataFrame) -> None:
    """Dot plot: official F1 mean +- SD for baselines, retrieval and reference."""
    main = cmp[cmp.group.isin(["baseline", "reference"])].sort_values("official_f1_mean")
    colour = {
        "majority": GREY,
        "tfidf_logreg": ORANGE,
        "tfidf_linear_svm": ORANGE,
        "retrieval_bm25": AQUA,
        "retrieval_dense": AQUA,
        "retrieval_rrf": AQUA,
        "frozen_svm": BLUE,
    }
    fig, ax = plt.subplots(figsize=(5.6, 0.36 * len(main) + 0.8))
    y = np.arange(len(main))
    cols = [colour.get(s, GREY) for s in main.system]
    ax.errorbar(
        main.official_f1_mean, y, xerr=main.official_f1_sd, fmt="none", ecolor=cols, elinewidth=2
    )
    ax.scatter(main.official_f1_mean, y, c=cols, s=36, zorder=3, edgecolor="white", linewidth=1.2)
    for yy, v in zip(y, main.official_f1_mean, strict=True):
        ax.text(v, yy + 0.22, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_yticks(y, [plain(LABELS.get(s, s)) for s in main.system])
    ax.set_xlabel("Official F1, mean ± SD over seeds 42/100/2026")
    ax.set_xlim(0.3, 0.85)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / "fig_systems.pdf")
    plt.close(fig)


def fig_ablations(cmp: pd.DataFrame) -> None:
    """Ablation deltas with paired bootstrap intervals."""
    abl = cmp[cmp.group == "ablation"].sort_values("diff_vs_ref")
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    y = np.arange(len(abl))
    sig = abl.get("holm_p", pd.Series(np.nan, index=abl.index)) < 0.05
    cols = [ORANGE if s else BLUE for s in sig]
    ax.hlines(y, abl.diff_ci_low * 100, abl.diff_ci_high * 100, colors=cols, lw=2)
    ax.scatter(abl.diff_vs_ref * 100, y, c=cols, s=30, zorder=3, edgecolor="white", linewidth=1.2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y, [plain(LABELS.get(s, s)) for s in abl.system])
    ax.set_xlabel(
        "Δ official F1 vs. reference (points)\nbars: 95% paired bootstrap interval over words"
    )
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ablations.pdf")
    plt.close(fig)


def fig_layers() -> None:
    """Single-layer sweep curve with the reference level (seeds 42/100/2026)."""
    sweep = pd.read_csv(RES / "sweep_layers_seeds_42_100_2026.csv")
    single = sweep[sweep.system.str.startswith("layer_")].copy()
    single["layer"] = single.system.str[-2:].astype(int)
    ref = sweep.loc[sweep.system == "frozen_svm", "official_f1_mean"].item()
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    ax.errorbar(
        single.layer,
        single.official_f1_mean,
        yerr=single.official_f1_sd,
        color=BLUE,
        marker="o",
        ms=4,
        lw=2,
        capsize=0,
    )
    ax.axhline(ref, color=ORANGE, lw=1.5, ls="--")
    ax.text(1.1, ref + 0.004, f"reference (9–12 ⊕ 5–8) {ref:.3f}", color=INK, fontsize=7.5)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("XLM-R layer (single-layer target features)")
    ax.set_ylabel("Official F1")
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "fig_layers.pdf")
    plt.close(fig)


def fig_transfer() -> None:
    """Per-word within-word AUC of the English-trained matcher on Swedish, with the 0.60 bar."""
    t = pd.read_csv(RES / "transfer_frozen_per_word_auc_adr0027.csv").sort_values(
        "mean_within_word_auc_3_seeds"
    )
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    y = np.arange(len(t))
    ax.barh(y, t.mean_within_word_auc_3_seeds - 0.5, left=0.5, color=BLUE, height=0.55)
    ax.axvline(0.5, color=INK2, lw=0.8)
    ax.axvline(0.6, color=ORANGE, lw=1.5, ls="--")
    ax.text(0.605, -0.9, "pre-registered bar 0.60", color=INK, fontsize=7.5)
    ax.set_yticks(y, t.word)
    ax.set_xlabel("Within-word AUC (mean of 3 seeds); 0.5 = chance")
    ax.set_xlim(0.4, 0.82)
    fig.tight_layout()
    fig.savefig(FIG / "fig_transfer.pdf")
    plt.close(fig)


def fig_margin() -> None:
    """Error rate by distance from the calibrated threshold."""
    m = pd.read_csv(RES / "error_by_margin_seed42.csv")
    fig, ax = plt.subplots(figsize=(4.4, 2.4))
    x = np.arange(len(m))
    ax.bar(x, m.error_rate * 100, color=BLUE, width=0.6)
    for xx, (e, n) in enumerate(zip(m.error_rate, m.usages, strict=True)):
        ax.text(
            xx, e * 100 + 0.8, f"{e:.0%}\n(n={n})", ha="center", va="bottom", fontsize=7, color=INK
        )
    ax.set_xticks(x, ["0–.05", ".05–.10", ".10–.20", ".20–.30", ">.30"][: len(m)])
    ax.set_xlabel("|score − calibrated threshold|")
    ax.set_ylabel("Error rate (%)")
    ax.set_ylim(0, float(m.error_rate.max()) * 135)
    fig.tight_layout()
    fig.savefig(FIG / "fig_margin.pdf")
    plt.close(fig)


def fig_per_word() -> None:
    """Per-word official F1 (seed mean) of reference, best classical and RRF retrieval."""
    pw = pd.read_csv(RES / "per_word_f1_seeds_42_100_2026.csv", index_col=0)
    order = pw["frozen_svm"].sort_values().index
    series = [
        ("majority", GREY, "s"),
        ("retrieval_rrf", AQUA, "^"),
        ("tfidf_linear_svm", ORANGE, "D"),
        ("frozen_svm", BLUE, "o"),
    ]
    series = [s for s in series if s[0] in pw]
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    y = np.arange(len(order))
    ax.hlines(
        y,
        pw.loc[order, [s for s, _, _ in series]].min(1),
        pw.loc[order, [s for s, _, _ in series]].max(1),
        color="#e0e0e0",
        lw=1.5,
    )
    for s, c, m in series:
        ax.scatter(
            pw.loc[order, s],
            y,
            color=c,
            marker=m,
            s=32,
            zorder=3,
            edgecolor="white",
            linewidth=1.1,
            label=plain(LABELS[s]),
        )
    ax.set_yticks(y, order)
    ax.set_xlabel("Official F1 for the word (mean of 3 seeds)")
    ax.set_xlim(0.25, 1.0)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.42, -0.18), ncol=2)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / "fig_per_word.pdf")
    plt.close(fig)


def subtask1_table() -> None:
    """Subtask 1 system vs label-free baselines."""
    t = pd.read_csv(RES / "subtask1_baselines.csv")
    names = {
        "silhouette_clustering": r"\textbf{Silhouette clustering (ours)}",
        "one_cluster": "One cluster per word",
        "singletons": "One cluster per usage",
        "random_same_k": "Random partition, same $k$ (20 seeds)",
    }
    lines = [
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"System & B$^3$ precision & B$^3$ recall & B$^3$ F1 (1a) & Spearman $\rho$ (1b) \\",
        r"\midrule",
    ]
    for _, r in t.iterrows():
        f1 = f"{r.bcubed_f1:.4f}"
        rho = f"{r.spearman_1b:.4f}"
        if r.system == "random_same_k":
            f1 += f" $\\pm$ {r.bcubed_f1_sd:.4f}"
            rho += f" $\\pm$ {r.spearman_1b_sd:.4f}"
        lines.append(
            f"{names.get(r.system, esc(r.system))} & {r.bcubed_precision:.4f} & {r.bcubed_recall:.4f} & {f1} & {rho} \\\\"
        )
    write("subtask1.tex", [*lines, r"\bottomrule", r"\end{tabular}"])


def error_tables() -> None:
    """Attribute effects and primary categories of the reference system (seed 42)."""
    a = pd.read_csv(RES / "error_attributes_seed42.csv")
    lines = [
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"Attribute (defined in advance) & $n$ & Err.\ rate & Rest & RR & Holm $p$ & Within-word $\Delta$ (words) \\",
        r"\midrule",
    ]
    for _, r in a.iterrows():
        ww = (
            "--"
            if pd.isna(r.within_word_gap)
            else f"{r.within_word_gap * 100:+.1f} ({int(r.words_compared)})"
        )
        desc = esc(r.description).replace(">=", r"$\geq$")
        lines.append(
            f"{desc} & {int(r.usages)} & {r.error_rate * 100:.1f}\\% & {r.error_rate_rest * 100:.1f}\\% & "
            f"{r.risk_ratio:.2f} & {fmt_p(r.holm_p)} & {ww} \\\\"
        )
    write("error_attributes.tex", [*lines, r"\bottomrule", r"\end{tabular}"])

    p = pd.read_csv(RES / "error_primary_seed42.csv", index_col=0)
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Primary category & FP & FN & Total & Share \\",
        r"\midrule",
    ]
    for cat, r in p.iterrows():
        lines.append(
            f"{esc(cat)[:1].upper() + esc(cat)[1:]} &{int(r.false_positive)} & {int(r.false_negative)} & {int(r.total)} & {r.share * 100:.1f}\\% \\\\"
        )
    lines += [
        r"\midrule",
        f"All errors & {int(p.false_positive.sum())} & {int(p.false_negative.sum())} & {int(p.total.sum())} & 100\\% \\\\",
    ]
    write("error_primary.tex", [*lines, r"\bottomrule", r"\end{tabular}"])

    w = pd.read_csv(RES / "error_by_word_seed42.csv", index_col=0)
    pw = pd.read_csv(RES / "per_word_f1_seeds_42_100_2026.csv", index_col=0)["frozen_svm"]
    lines = [
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Word & F1 (3 seeds) & Err.\ rate & FP & FN & Recall (def./other) \\",
        r"\midrule",
    ]
    for word in pw.sort_values().index:
        r = w.loc[word]
        lines.append(
            f"\\word{{{word}}} & {pw[word]:.3f} & {r.error_rate:.3f} & {int(r.false_positive)} & "
            f"{int(r.false_negative)} & {r.positive_recall:.2f} / {r.negative_recall:.2f} \\\\"
        )
    write("error_by_word.tex", [*lines, r"\bottomrule", r"\end{tabular}"])


def main() -> None:
    """Build all assets that have their source CSV available."""
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    cmp = pd.read_csv(COMPARISON)
    comparison_tables(cmp)
    fig_systems(cmp)
    fig_ablations(cmp)
    fig_layers()
    fig_transfer()
    for path, build in (
        ("error_by_margin_seed42.csv", fig_margin),
        ("per_word_f1_seeds_42_100_2026.csv", fig_per_word),
        ("subtask1_baselines.csv", subtask1_table),
        ("error_attributes_seed42.csv", error_tables),
    ):
        if (RES / path).exists():
            build()
        else:
            print(f"skipped (missing {path})")
    stability = RES / "seed_stability_seed42.json"
    if stability.exists():
        print(json.loads(stability.read_text(encoding="utf-8")))
    print("report assets written to", TAB, "and", FIG)


if __name__ == "__main__":
    main()
