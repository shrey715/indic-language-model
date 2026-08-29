"""
test_dataset.py (scripts.train)

Purpose: Tests for binarization and batch sampling -- a tiny real
SentencePiece model (not a mock) trained on a fixture corpus, mirroring the
tokenizer test suite's approach, plus a synthetic known-array test for the
get_batch window/target alignment.

Usage:
    uv run pytest scripts/train/test_dataset.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import json

import numpy as np
import sentencepiece as spm

from scripts.train.dataset import DTYPE, binarize_split, get_batch

FIXTURE_DOCS = [
    "यह एक परीक्षण दस्तावेज़ है।",
    "यह दूसरा दस्तावेज़ है, थोड़ा लंबा।",
    "तीसरा दस्तावेज़ छोटा है।",
] * 50  # repeated so BPE training has enough signal to produce a non-trivial vocab


def _train_tiny_tokenizer(tmp_path: Path) -> Path:
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("\n".join(FIXTURE_DOCS), encoding="utf-8")
    model_prefix = tmp_path / "tiny_bpe"
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(model_prefix),
        vocab_size=320,  # byte_fallback=True reserves 256 byte pieces + meta pieces; must clear that floor
        model_type="bpe",
        character_coverage=1.0,
        byte_fallback=True,
    )
    return model_prefix.with_suffix(".model")


def test_binarize_split_produces_expected_dtype_and_length(tmp_path: Path):
    """
    Purpose: Confirm binarize_split writes a uint16 memmap whose length
        matches the tokenizer's own encoded token count for the fixture.
    """
    tokenizer_path = _train_tiny_tokenizer(tmp_path)
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    expected_tokens = sum(len(sp.encode(doc, out_type=int, add_eos=True)) for doc in FIXTURE_DOCS)

    jsonl_path = tmp_path / "split.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for doc in FIXTURE_DOCS:
            f.write(json.dumps({"text": doc}, ensure_ascii=False) + "\n")

    out_bin_path = tmp_path / "split.bin"
    stats = binarize_split(jsonl_path, tokenizer_path, out_bin_path)

    assert stats.n_docs == len(FIXTURE_DOCS)
    assert stats.n_tokens == expected_tokens

    arr = np.memmap(out_bin_path, dtype=DTYPE, mode="r")
    assert arr.dtype == np.dtype(DTYPE)
    assert len(arr) == expected_tokens


def test_get_batch_window_target_alignment():
    """
    Purpose: Assert y is exactly x shifted by one position -- the
        next-token-prediction target relationship get_batch must produce.
    """
    data = np.arange(1000, dtype=DTYPE)
    x, y = get_batch(data, seq_len=16, batch_size=8, device="cpu")
    assert x.shape == (8, 16)
    assert y.shape == (8, 16)
    assert bool((y == x + 1).all())
