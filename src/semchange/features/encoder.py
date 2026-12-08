"""Pinned, hash-verified XLM-R encoder (frozen, fp32)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

REPO = "FacebookAI/xlm-roberta-base"
REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
FILE_SHA256 = {
    "config.json": "d66ed8cd4f2a93b358c245e50736fa389ed4f35c0bae7aad0b32abb20c62b579",
    "model.safetensors": "6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb",
    "tokenizer.json": "a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c",
    "tokenizer_config.json": "994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
}
HIDDEN = 768
N_STATES = 13  # embeddings + 12 transformer layers


@dataclass
class Encoder:
    """A loaded tokenizer/model pair together with its device and pinned revision."""

    tokenizer: object
    model: object
    device: str
    revision: str = REVISION


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, streamed in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_files(folder: Path, expected: dict[str, str] | None = None) -> None:
    """Raise if any pinned encoder file does not match its recorded hash."""
    for name, digest in (expected or FILE_SHA256).items():
        if sha256_file(folder / name) != digest:
            raise ValueError(f"Pinned encoder file hash mismatch: {folder / name}")


def fetch(folder: Path | None = None) -> Path:
    """Find in the local HF cache first, or download the pinned snapshot and verify hashes."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    def _download(local_only: bool) -> Path:
        return Path(
            snapshot_download(
                REPO,
                revision=REVISION,
                allow_patterns=list(FILE_SHA256),
                local_dir=str(folder) if folder else None,
                local_files_only=local_only,
            )
        )

    try:
        path = _download(True)
    except (OSError, ValueError, LocalEntryNotFoundError):
        path = _download(False)
    verify_files(path)
    return path


def load_encoder(device: str | None = None, folder: Path | None = None) -> Encoder:
    """Load the frozen encoder; ``device`` defaults to CUDA when available, else CPU."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    path = fetch(folder)
    tokenizer = AutoTokenizer.from_pretrained(str(path), use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Offset-based extraction requires the fast tokenizer")
    model = AutoModel.from_pretrained(str(path), add_pooling_layer=False, dtype=torch.float32)
    model = model.eval().requires_grad_(False).to(device)
    return Encoder(tokenizer=tokenizer, model=model, device=device)


def load_tokenizer(folder: Path | None = None) -> object:
    """The pinned fast tokenizer alone (cheap; no model weights are loaded)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(fetch(folder)), use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Offset-based extraction requires the fast tokenizer")
    return tokenizer


def default_device() -> str:
    """'cuda' when a GPU is available, otherwise 'cpu'."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
