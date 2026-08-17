"""
test_train.py (scripts.processing.tokenizer)

Purpose: Fast, local, network-free regression checks for train.py's shared
BPE training/measurement logic -- the code every vocab-sweep run and both
languages' train_tokenizer.py entry points depend on. Trains tiny real
SentencePiece models on small fixture corpora (sub-second) rather than
mocking SentencePiece itself, so these exercise the real library, just at a
scale that doesn't need the actual multi-GB project corpus.

Usage:
    uv run pytest scripts/processing/tokenizer/test_train.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import pytest
import sentencepiece as spm

from scripts.processing.tokenizer.train import extract_corpus_file, measure_fertility, train_bpe_tokenizer


def test_extract_corpus_file_skips_empty_and_missing_text(tmp_path):
    jsonl_path = tmp_path / "train.jsonl"
    jsonl_path.write_text(
        '{"text": "पहिलो   दस्तावेज"}\n'
        '{"text": ""}\n'
        '{"other_field": "no text key"}\n'
        '{"text": "दोस्रो दस्तावेज"}\n',
        encoding="utf-8",
    )
    out_path = tmp_path / "corpus.txt"

    n = extract_corpus_file(jsonl_path, out_path)

    assert n == 2
    # whitespace is collapsed via " ".join(text.split())
    assert out_path.read_text(encoding="utf-8").splitlines() == ["पहिलो दस्तावेज", "दोस्रो दस्तावेज"]


def test_extract_corpus_file_respects_max_docs(tmp_path):
    jsonl_path = tmp_path / "train.jsonl"
    jsonl_path.write_text("\n".join(f'{{"text": "कागजात {i}"}}' for i in range(10)) + "\n", encoding="utf-8")
    out_path = tmp_path / "corpus.txt"

    n = extract_corpus_file(jsonl_path, out_path, max_docs=3)

    assert n == 3
    assert len(out_path.read_text(encoding="utf-8").splitlines()) == 3


TINY_VOCAB_SIZE = 600  # train.py's byte_fallback=True (256 pieces) + meta pieces + the full
# Devanagari base-alphabet seed (128 chars, see train.py's base-alphabet-seeding note) + this
# fixture's own distinct characters already needs >= 398 -- must also stay under the max vocab
# size SentencePiece can actually produce from this tiny corpus (confirmed empirically: 814:
# too-small fixture text plus split_digits=True leaves limited room for BPE merges beyond the
# required/seeded chars). 600 sits with comfortable margin on both sides.


@pytest.fixture
def tiny_trained_model(tmp_path) -> Path:
    """A real, tiny SentencePiece BPE model trained on a small fixture corpus."""
    corpus_path = tmp_path / "corpus.txt"
    lines = [f"नेपाल भारत चीन युरोप अमेरिका अफ्रिका वाक्य नम्बर {i}" for i in range(60)]
    corpus_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    output_prefix = tmp_path / "test_model"
    train_bpe_tokenizer(corpus_path, output_prefix, vocab_size=TINY_VOCAB_SIZE)
    return output_prefix.with_suffix(".model")


def test_train_bpe_tokenizer_produces_model_and_vocab_files(tiny_trained_model):
    assert tiny_trained_model.exists()
    vocab_path = tiny_trained_model.with_suffix(".vocab")
    assert vocab_path.exists()

    sp = spm.SentencePieceProcessor(model_file=str(tiny_trained_model))
    assert sp.vocab_size() == TINY_VOCAB_SIZE


def test_measure_fertility_known_input(tiny_trained_model):
    texts = ["नेपाल भारत चीन", "युरोप अमेरिका"]

    stats = measure_fertility(tiny_trained_model, texts)

    assert stats.words == 5  # 3 + 2 words across both texts
    assert stats.tokens > 0
    assert stats.fertility == stats.tokens / stats.words
    assert 0.0 <= stats.unk_rate <= 1.0
    assert 0.0 <= stats.byte_fallback_rate <= 1.0


def test_measure_fertility_empty_texts(tiny_trained_model):
    stats = measure_fertility(tiny_trained_model, [])

    assert stats.words == 0
    assert stats.tokens == 0
    assert stats.fertility == float("inf")
    assert stats.unk_rate == 0.0
    assert stats.byte_fallback_rate == 0.0
