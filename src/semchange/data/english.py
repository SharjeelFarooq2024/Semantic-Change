"""English multi-sense training pairs for word-agnostic definition matching (ADR 0026).

Sentences: Zenodo 10.5281/zenodo.21703081 (CC-BY-4.0). Definitions: public file of
ChangeIsKey/historical-word-usage-generation joined by OED ``sense_id``. Both are downloaded on
demand into a cache directory, hash-verified, and never committed to this repository.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from semchange.models.cross_encoder import mark_target

SENTENCES_URL = "https://zenodo.org/records/21703081/files/sentences.zip?download=1"
SENTENCES_NAME = "sentences.zip"
SENTENCES_SHA256 = "5a7bc03af93ea26d57f93e47c30e5d88d8686297b5b38bbbdcc1bfab804182d5"
HWUG_COMMIT = "1f0213b9b85f088d31de1e6d33a805aa2f0333db"
DEFINITIONS_URL = (
    "https://raw.githubusercontent.com/ChangeIsKey/historical-word-usage-generation/"
    f"{HWUG_COMMIT}/datasets/generated_usages/gpt4_predictions.jsonl"
)
DEFINITIONS_NAME = "gpt4_predictions.jsonl"
DEFINITIONS_SHA256 = "19849d77ff94dde607b65d8f0d03500f0c1de103987c1aa57828a3a0a5a74e86"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _ensure(path: Path, url: str, sha256: str) -> Path:
    if path.exists() and _sha256(path) == sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as out:
        while block := response.read(1 << 20):
            out.write(block)
    if _sha256(tmp) != sha256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"Checksum mismatch for {path.name}; refusing to use it")
    tmp.replace(path)
    return path


def fetch(cache_dir: Path | str) -> tuple[Path, Path]:
    """Download (if needed) and verify both files; returns (sentences.zip, definitions.jsonl)."""
    cache = Path(cache_dir)
    return (
        _ensure(cache / SENTENCES_NAME, SENTENCES_URL, SENTENCES_SHA256),
        _ensure(cache / DEFINITIONS_NAME, DEFINITIONS_URL, DEFINITIONS_SHA256),
    )


def load_sentences(zip_path: Path) -> pd.DataFrame:
    """All generated sentences with valid half-open target offsets."""
    rows: list[dict[str, object]] = []
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if not name.endswith(".jsonl"):
                continue
            with archive.open(name) as handle:
                rows.extend(json.loads(line) for line in handle if line.strip())
    frame = pd.DataFrame(rows)
    text_len = frame["text"].str.len()
    valid = (frame["start"] >= 0) & (frame["start"] < frame["end"]) & (frame["end"] <= text_len)
    return frame[valid].reset_index(drop=True)


def load_definitions(path: Path) -> dict[str, str]:
    """Map each OED `sense_id` to its definition from the generation-repo file."""
    out: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            out[record["sense_id"]] = record["definition"]
    return out


@dataclass(frozen=True)
class PairSet:
    """Parallel arrays describing (definition side, usage side, label) pairs."""

    left: list[str]
    right: list[str]
    label: np.ndarray
    lemma: np.ndarray
    text: list[str]  # raw usage sentence (unmarked), one entry per pair
    start: np.ndarray  # target offsets inside ``text``
    end: np.ndarray
    definition: list[str]  # raw definition (no lemma prefix) per pair


def _build(
    sentences: pd.DataFrame,
    definitions: dict[str, str],
    n_usages: int,
    rng: np.random.RandomState,
    radius: int,
) -> PairSet:
    senses_by_lemma = sentences.groupby("lemma")["sense_id"].unique().to_dict()
    usable = sentences[sentences["lemma"].map(lambda lemma: len(senses_by_lemma[lemma]) >= 2)]
    n_senses = usable["sense_id"].nunique()
    cap = max(1, int(np.ceil(n_usages / max(n_senses, 1))))
    shuffled = usable.sample(frac=1.0, random_state=int(rng.randint(1 << 30)))
    capped = shuffled.groupby("sense_id").head(cap)  # uniform over senses
    sampled = capped.sample(frac=1.0, random_state=int(rng.randint(1 << 30))).head(n_usages)
    left: list[str] = []
    right: list[str] = []
    label: list[int] = []
    lemmas: list[str] = []
    texts: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    raw_defs: list[str] = []
    columns = (
        sampled["lemma"],
        sampled["sense_id"],
        sampled["text"],
        sampled["start"],
        sampled["end"],
    )
    for lemma, sense_id, text, start, end in zip(*columns, strict=True):
        usage = mark_target(str(text), int(start), int(end), radius)
        others = [s for s in senses_by_lemma[lemma] if s != sense_id]
        negative = others[rng.randint(len(others))]
        for sense, y in ((str(sense_id), 1), (str(negative), 0)):
            left.append(f"{lemma}: {definitions[sense]}")
            right.append(usage)
            label.append(y)
            lemmas.append(str(lemma))
            texts.append(str(text))
            starts.append(int(start))
            ends.append(int(end))
            raw_defs.append(definitions[sense])
    return PairSet(
        left,
        right,
        np.array(label, dtype=int),
        np.array(lemmas),
        texts,
        np.array(starts),
        np.array(ends),
        raw_defs,
    )


def build_pairs(
    sentences: pd.DataFrame,
    definitions: dict[str, str],
    *,
    n_train_usages: int,
    n_val_usages: int,
    val_lemma_fraction: float = 0.1,
    radius: int = 160,
    seed: int = 42,
) -> tuple[PairSet, PairSet]:
    """Train and validation pairs with disjoint lemmas. Each usage yields one positive and one
    negative pair (another sense of the same lemma); only senses with a definition are used."""
    sentences = sentences[sentences["sense_id"].isin(definitions)]
    lemmas = np.array(sorted(sentences["lemma"].unique()))
    rng = np.random.RandomState(seed)
    val_lemmas = set(rng.permutation(lemmas)[: max(1, int(len(lemmas) * val_lemma_fraction))])
    is_val = sentences["lemma"].isin(val_lemmas)
    train = _build(sentences[~is_val], definitions, n_train_usages, rng, radius)
    val = _build(sentences[is_val], definitions, n_val_usages, rng, radius)
    return train, val
