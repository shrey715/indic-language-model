"""
train_tokenizer.py (nepali.tokenizer)

Purpose: CLI entry point -- trains a from-scratch BPE tokenizer on Nepali's
own cleaned corpus (nepali/data/processed/train/train.jsonl), independent of
Hindi's (docs/directive_phase1.md section 1, constraint 1: no shared data,
vocab, or weights between languages). Thin wrapper around the shared
training/measurement logic in scripts/processing/tokenizer/train.py -- see
that module's docstring for the config choices (BPE, byte_fallback,
character_coverage, identity normalization) and why they're set that way.

Vocab sweep: scripts.processing.tokenizer.train.VOCAB_SWEEP, shared with
Hindi so both languages are compared on the same vocab-size grid. Run with
--vocab-size to train one size, or --sweep to train the full sweep and
report fertility/UNK-rate for each (see scripts/processing/sweep_tokenizer_vocab.py
for the cross-language comparison version of this).

Usage:
    uv run nepali/tokenizer/train_tokenizer.py --vocab-size 16000
    uv run nepali/tokenizer/train_tokenizer.py --sweep
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import argparse
import json

from scripts.common.paths import get_repo_root
from scripts.processing.tokenizer.train import VOCAB_SWEEP, extract_corpus_file, measure_fertility, train_bpe_tokenizer

LANG = "nepali"
HELD_OUT_SAMPLE_SIZE = 20_000  # documents from val.jsonl used to score fertility/UNK-rate


def train_one(repo_root: Path, vocab_size: int, corpus_path: Path, held_out_texts: list[str]) -> None:
    """
    Purpose: Train one BPE tokenizer at a given vocab size and report its
        fertility/UNK-rate on the held-out sample.
    Parameters:
        repo_root: Repository root path.
        vocab_size: Target vocabulary size for this run.
        corpus_path: Plain-text training corpus (already extracted from train.jsonl).
        held_out_texts: Cleaned document texts from val.jsonl, for fertility measurement.
    Return: None (writes the trained model under nepali/tokenizer/, prints a report).
    """
    output_prefix = repo_root / LANG / "tokenizer" / "models" / f"{LANG}_bpe_{vocab_size}"
    print(f"[{LANG.upper()}] Training vocab_size={vocab_size:,}...")
    train_bpe_tokenizer(corpus_path, output_prefix, vocab_size)

    stats = measure_fertility(output_prefix.with_suffix(".model"), held_out_texts)
    print(
        f"  vocab={stats.vocab_size:,} words={stats.words:,} tokens={stats.tokens:,} "
        f"fertility={stats.fertility:.3f} unk_rate={stats.unk_rate:.4%} "
        f"byte_fallback_rate={stats.byte_fallback_rate:.4%}"
    )


def main() -> None:
    """
    Purpose: CLI entry point -- extracts Nepali's cleaned training corpus to
        plain text once, then trains one or all swept vocab sizes against it.
    Parameters: None (arguments are read from sys.argv via argparse).
    Return: None.
    """
    parser = argparse.ArgumentParser(description="Train a from-scratch BPE tokenizer for Nepali.")
    parser.add_argument("--vocab-size", type=int, default=None, help="Train a single vocab size (e.g. 16000)")
    parser.add_argument("--sweep", action="store_true", help=f"Train all of {VOCAB_SWEEP} and report fertility/UNK-rate for each")
    parser.add_argument("--limit-docs", type=int, default=None, help="Cap training-corpus documents (for a quick test run)")
    args = parser.parse_args()

    if not args.vocab_size and not args.sweep:
        parser.error("Specify --vocab-size N or --sweep")

    repo_root = get_repo_root()
    train_jsonl = repo_root / LANG / "data" / "processed" / "train" / "train.jsonl"
    val_jsonl = repo_root / LANG / "data" / "processed" / "val" / "val.jsonl"
    corpus_path = repo_root / LANG / "tokenizer" / "_train_corpus.txt"

    print(f"[{LANG.upper()}] Extracting training corpus from {train_jsonl}...")
    n_docs = extract_corpus_file(train_jsonl, corpus_path, max_docs=args.limit_docs)
    print(f"  {n_docs:,} documents written to {corpus_path}")

    held_out_texts = []
    with open(val_jsonl, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= HELD_OUT_SAMPLE_SIZE:
                break
            line = line.strip()
            if not line:
                continue
            text = json.loads(line).get("text", "")
            if text:
                held_out_texts.append(text)
    print(f"  {len(held_out_texts):,} held-out documents from {val_jsonl} for fertility measurement")

    vocab_sizes = VOCAB_SWEEP if args.sweep else [args.vocab_size]
    for vocab_size in vocab_sizes:
        train_one(repo_root, vocab_size, corpus_path, held_out_texts)


if __name__ == "__main__":
    main()
