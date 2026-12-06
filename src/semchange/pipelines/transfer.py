"""English-to-Swedish transfer of a definition matcher (pre-registered in ADR 0026)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from semchange.config import TransferConfig
from semchange.data import english
from semchange.data.load import load_definitions, load_training
from semchange.eval.metrics import official_f1
from semchange.eval.stats import paired_bootstrap
from semchange.features.encoder import Encoder
from semchange.models.cross_encoder import CrossEncoderHead, CrossEncoderParams, mark_target
from semchange.paths import resolve_data_dir
from semchange.runs import new_run


def best_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """Cut-off maximising macro-F1 on (English validation) pairs only."""
    grid = np.linspace(0.05, 0.95, 91)
    values = [f1_score(y, scores >= t, average="macro", zero_division=0) for t in grid]
    return float(grid[int(np.argmax(values))])


def swedish_pairs(
    frame: pd.DataFrame, definitions: pd.DataFrame, radius: int
) -> tuple[list[str], list[str]]:
    """Definition-side and usage-side texts for each Swedish usage."""
    defs = dict(zip(definitions["word"], definitions["definition"], strict=True))
    left = [f"{w}: {defs[w]}" for w in frame["word"]]
    right = [
        mark_target(t, int(s), int(e), radius)
        for t, s, e in zip(frame["text"], frame["start"], frame["end"], strict=True)
    ]
    return left, right


def swedish_metrics(frame: pd.DataFrame, scores: np.ndarray, threshold: float) -> dict[str, object]:
    """Zero-shot Swedish metrics: within-word and pooled AUC, official F1."""
    word_auc = {
        str(w): float(roc_auc_score(g["label"], scores[g.index]))
        for w, g in frame.groupby("word")
        if g["label"].nunique() == 2
    }
    ci = paired_bootstrap(np.array(list(word_auc.values())) - 0.5, seed=0)
    return {
        "within_word_auc": word_auc,
        "mean_within_word_auc": float(np.mean(list(word_auc.values()))),
        "mean_auc_ci_low": ci["ci_low"] + 0.5,
        "mean_auc_ci_high": ci["ci_high"] + 0.5,
        "pooled_auc": float(roc_auc_score(frame["label"], scores)),
        "official_f1_at_english_threshold": official_f1(
            frame["word"], frame["label"], scores >= threshold
        ),
        "official_f1_at_0.5": official_f1(frame["word"], frame["label"], scores >= 0.5),
        "english_threshold": threshold,
        "predicted_positive_rate": float((scores >= threshold).mean()),
    }


def frozen_probe(
    cfg: TransferConfig, train: english.PairSet, val: english.PairSet
) -> dict[str, float]:
    """Is there any definition-matching signal in frozen XLM-R features? (English diagnostic only.)"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from semchange.features.definitions import pair_features
    from semchange.features.encoder import load_encoder
    from semchange.features.extract import extract_layer_means
    from semchange.features.pooling import PoolingSpec, build_features

    encoder = load_encoder(cfg.device)

    def vectors(pairs: english.PairSet) -> tuple[np.ndarray, np.ndarray]:
        usages = pd.DataFrame({"text": pairs.text, "start": pairs.start, "end": pairs.end})
        usage = build_features(
            extract_layer_means(usages, encoder, batch_size=64, log=False), PoolingSpec()
        )
        unique = sorted(set(pairs.definition))
        defs = pd.DataFrame({"text": unique, "start": 0, "end": [len(d) for d in unique]})
        encoded = build_features(
            extract_layer_means(defs, encoder, radius=10_000, batch_size=64, log=False),
            PoolingSpec(),
        )
        lookup = dict(zip(unique, encoded, strict=True))
        return usage, np.stack([lookup[d] for d in pairs.definition])

    tr_u, tr_d = vectors(train)
    va_u, va_d = vectors(val)
    cosine = (va_u * va_d).sum(axis=1)
    scaler = StandardScaler().fit(pair_features(tr_u, tr_d))
    model = LogisticRegression(C=0.01, max_iter=2000).fit(
        scaler.transform(pair_features(tr_u, tr_d)), train.label
    )
    scores = model.predict_proba(scaler.transform(pair_features(va_u, va_d)))[:, 1]
    return {
        "english_val_auc_cosine": float(roc_auc_score(val.label, cosine)),
        "english_val_auc_logreg": float(roc_auc_score(val.label, scores)),
        "train_pairs": len(train.label),
        "val_pairs": len(val.label),
    }


def fit_and_score(
    train_u: np.ndarray,
    train_d: np.ndarray,
    train_y: np.ndarray,
    val_u: np.ndarray,
    val_d: np.ndarray,
    test_u: np.ndarray,
    test_d: np.ndarray,
    c: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure core of ADR 0027: logistic regression on [u, d, u*d, |u-d|]; returns (val scores, test scores)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from semchange.features.definitions import pair_features

    scaler = StandardScaler().fit(pair_features(train_u, train_d))
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=2000).fit(
        scaler.transform(pair_features(train_u, train_d)), train_y
    )

    def score(u: np.ndarray, d: np.ndarray) -> np.ndarray:
        return model.predict_proba(scaler.transform(pair_features(u, d)))[:, 1]

    return score(val_u, val_d), score(test_u, test_d)


def encode_usage_and_definition(
    encoder: Encoder, texts: list[str], starts: np.ndarray, ends: np.ndarray, definitions: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Reference-recipe usage vectors and whole-definition vectors, aligned row by row."""
    from semchange.features.extract import extract_layer_means
    from semchange.features.pooling import PoolingSpec, build_features

    usages = pd.DataFrame({"text": texts, "start": starts, "end": ends})
    usage = build_features(
        extract_layer_means(usages, encoder, batch_size=64, log=False), PoolingSpec()
    )
    unique = sorted(set(definitions))
    defs = pd.DataFrame({"text": unique, "start": 0, "end": [len(d) for d in unique]})
    encoded = build_features(
        extract_layer_means(defs, encoder, radius=10_000, batch_size=64, log=False),
        PoolingSpec(),
    )
    lookup = dict(zip(unique, encoded, strict=True))
    return usage, np.stack([lookup[d] for d in definitions])


def run_frozen_lr(cfg: TransferConfig, root: Path | None = None) -> Path:
    """English-trained frozen-feature matcher tested zero-shot on Swedish (ADR 0027)."""
    from semchange.features.encoder import load_encoder

    data = resolve_data_dir(cfg.data_dir)
    frame, sv_defs = load_training(data), load_definitions(data)
    sentences_zip, definitions_file = english.fetch(cfg.english_cache_dir)
    sentences = english.load_sentences(sentences_zip)
    en_defs = english.load_definitions(definitions_file)
    encoder = load_encoder(cfg.device)
    by_word = dict(zip(sv_defs["word"], sv_defs["definition"], strict=True))
    sv_u, sv_d = encode_usage_and_definition(
        encoder,
        frame["text"].tolist(),
        frame["start"].to_numpy(),
        frame["end"].to_numpy(),
        [by_word[w] for w in frame["word"]],
    )
    per_seed: dict[str, object] = {}
    table = frame[["word", "sentence_id", "label"]].copy()
    for seed in cfg.seeds:
        train, val = english.build_pairs(
            sentences,
            en_defs,
            n_train_usages=cfg.n_train_usages,
            n_val_usages=cfg.n_val_usages,
            val_lemma_fraction=cfg.val_lemma_fraction,
            radius=cfg.radius,
            seed=seed,
        )
        tr_u, tr_d = encode_usage_and_definition(
            encoder, train.text, train.start, train.end, train.definition
        )
        va_u, va_d = encode_usage_and_definition(
            encoder, val.text, val.start, val.end, val.definition
        )
        val_scores, sv_scores = fit_and_score(
            tr_u, tr_d, train.label, va_u, va_d, sv_u, sv_d, cfg.lr_c
        )
        threshold = best_threshold(val.label, val_scores)
        result = swedish_metrics(frame, sv_scores, threshold)
        result["english_validation"] = {
            "auc": float(roc_auc_score(val.label, val_scores)),
            "accuracy_at_0.5": float(((val_scores >= 0.5) == val.label).mean()),
            "pairs": len(val.label),
        }
        result["train_pairs"] = len(train.label)
        per_seed[str(seed)] = result
        table[f"score_seed{seed}"] = sv_scores
        print(
            f"seed {seed}: EN val AUC {result['english_validation']['auc']:.3f} | "  # type: ignore[index]
            f"SV mean within-word AUC {result['mean_within_word_auc']:.3f}",
            flush=True,
        )
    aucs = [float(r["mean_within_word_auc"]) for r in per_seed.values()]  # type: ignore[index]
    summary = {
        "task": "transfer",
        "system": "frozen_lr",
        "scope": "English-trained frozen-feature definition matcher scored zero-shot on the Swedish dev words "
        "(ADR 0027); development result, not a hidden-test score.",
        "mean_within_word_auc_by_seed": dict(zip(per_seed, aucs, strict=True)),
        "mean_within_word_auc_mean": float(np.mean(aucs)),
        "per_seed": per_seed,
    }
    folder = new_run(cfg.name, cfg, root)
    (folder / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    table.to_csv(folder / "predictions.csv", index=False)
    return folder


def run(cfg: TransferConfig, root: Path | None = None) -> Path:
    """Run the configured English-to-Swedish transfer experiment (ADR 0026/0027)."""
    if cfg.system == "frozen_lr":
        return run_frozen_lr(cfg, root)
    data = resolve_data_dir(cfg.data_dir)
    frame, definitions = load_training(data), load_definitions(data)
    sv_left, sv_right = swedish_pairs(frame, definitions, cfg.radius)
    sentences_zip, definitions_file = english.fetch(cfg.english_cache_dir)
    sentences = english.load_sentences(sentences_zip)
    en_defs = english.load_definitions(definitions_file)
    per_seed: dict[str, object] = {}
    table = frame[["word", "sentence_id", "label"]].copy()
    for seed in cfg.seeds:
        train, val = english.build_pairs(
            sentences,
            en_defs,
            n_train_usages=cfg.n_train_usages,
            n_val_usages=cfg.n_val_usages,
            val_lemma_fraction=cfg.val_lemma_fraction,
            radius=cfg.radius,
            seed=seed,
        )
        if cfg.probe:
            probe = frozen_probe(cfg, train, val)
            print(f"seed {seed}: frozen probe {probe}", flush=True)
            folder = new_run(cfg.name, cfg, root)
            (folder / "metrics.json").write_text(
                json.dumps({"task": "transfer", "probe": probe}, indent=2) + "\n", "utf-8"
            )
            return folder
        params = CrossEncoderParams(
            epochs=cfg.epochs,
            lr=cfg.lr,
            batch_size=cfg.batch_size,
            max_length=cfg.max_length,
            radius=cfg.radius,
            seed=seed,
        )
        head = CrossEncoderHead((train.left, train.right), params, cfg.device, cfg.log_every)
        head.fit(np.arange(len(train.label)), None, train.label)
        val_scores = head.predict_pairs(val.left, val.right)
        threshold = best_threshold(val.label, val_scores)
        if cfg.english_only:
            result: dict[str, object] = {}
            sv_scores = np.full(len(frame), np.nan)
        else:
            sv_scores = head.predict_pairs(sv_left, sv_right)
            result = swedish_metrics(frame, sv_scores, threshold)
        result["english_validation"] = {
            "auc": float(roc_auc_score(val.label, val_scores)),
            "accuracy_at_0.5": float(((val_scores >= 0.5) == val.label).mean()),
            "pairs": len(val.label),
        }
        result["train_pairs"] = len(train.label)
        per_seed[str(seed)] = result
        table[f"score_seed{seed}"] = sv_scores
        en_auc = result["english_validation"]["auc"]  # type: ignore[index]
        if cfg.english_only:
            print(f"seed {seed}: EN val AUC {en_auc:.3f} (Swedish not scored)", flush=True)
        else:
            print(
                f"seed {seed}: EN val AUC {en_auc:.3f} | "
                f"SV mean within-word AUC {result['mean_within_word_auc']:.3f}",
                flush=True,
            )
    if cfg.english_only:
        folder = new_run(cfg.name, cfg, root)
        en_val = {s: r["english_validation"] for s, r in per_seed.items()}  # type: ignore[index]
        (folder / "metrics.json").write_text(
            json.dumps(
                {
                    "task": "transfer",
                    "english_only": True,
                    "english_validation": en_val,
                    "mean_within_word_auc_mean": float(
                        np.mean([e["auc"] for e in en_val.values()])
                    ),
                },
                indent=2,
            )
            + "\n",
            "utf-8",
        )
        return folder
    aucs = [float(r["mean_within_word_auc"]) for r in per_seed.values()]  # type: ignore[index]
    summary = {
        "task": "transfer",
        "scope": "English-trained definition matcher scored zero-shot on the Swedish dev words (ADR 0026); "
        "development result, not a hidden-test score.",
        "mean_within_word_auc_by_seed": dict(zip(per_seed, aucs, strict=True)),
        "mean_within_word_auc_mean": float(np.mean(aucs)),
        "per_seed": per_seed,
    }
    folder = new_run(cfg.name, cfg, root)
    (folder / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    table.to_csv(folder / "predictions.csv", index=False)
    return folder
