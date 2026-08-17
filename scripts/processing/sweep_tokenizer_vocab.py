"""
sweep_tokenizer_vocab.py (scripts.processing)

Purpose: Cross-language tokenizer vocab sweep -- trains both Hindi and
Nepali BPE tokenizers at every size in scripts.processing.tokenizer.train.VOCAB_SWEEP
(the same grid for both languages, so the comparison is apples-to-apples),
using the shared training/measurement logic in scripts/processing/tokenizer/train.py.
Each language's own <lang>/tokenizer/train_tokenizer.py --sweep does the
same training for that language alone; this script exists specifically to
train every swept size for both languages in one run, not to duplicate the
training logic (both call the same shared functions).

The final vocab-size choice per language is justified from fertility/UNK-rate
numbers, not asserted upfront -- see scripts/processing/phase1_figs.py, which
reads the trained models this script produces directly via
train.measure_existing_sweep() rather than via any report file this script
writes (it doesn't write one -- see below).

Usage:
    uv run scripts/processing/sweep_tokenizer_vocab.py
    uv run scripts/processing/sweep_tokenizer_vocab.py --limit-docs 200000

Note: this script only trains + prints a console summary; it does not write
any report/phase1/ file itself (phase1_figs.py re-measures the already-
trained models directly instead -- see its docstring). This sidesteps a
clobber bug this script used to have: writing the *entire* combined report
each run meant running --lang hindi and --lang nepali as two separate
parallel processes let whichever finished last overwrite the other's
section, even though both languages' trained .model files were themselves
unaffected. Confirmed hitting this in practice once; recovered by
recomputing fertility against both already-trained model sets, no
retraining needed -- exactly what measure_existing_sweep() now does as a
matter of course, not a one-off recovery.
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import argparse
from typing import List

from scripts.common.paths import get_repo_root
from scripts.processing.tokenizer.train import (
    HELD_OUT_SAMPLE_SIZE,
    VOCAB_SWEEP,
    FertilityStats,
    extract_corpus_file,
    load_held_out_texts,
    measure_fertility,
    train_bpe_tokenizer,
)


def sweep_language(repo_root: Path, lang: str, limit_docs: int | None) -> List[FertilityStats]:
    """
    Purpose: Train every swept vocab size for one language and measure
        fertility/UNK-rate for each against that language's own held-out
        val split.
    Parameters:
        repo_root: Repository root path.
        lang: Language name ("hindi" or "nepali").
        limit_docs: Optional cap on training-corpus documents (for a quick sweep run).
    Return: List of FertilityStats, one per swept vocab size, in sweep order.
    """
    train_jsonl = repo_root / lang / "data" / "processed" / "train" / "train.jsonl"
    val_jsonl = repo_root / lang / "data" / "processed" / "val" / "val.jsonl"
    corpus_path = repo_root / lang / "tokenizer" / "_train_corpus.txt"

    print(f"[{lang.upper()}] Extracting training corpus...")
    n_docs = extract_corpus_file(train_jsonl, corpus_path, max_docs=limit_docs)
    print(f"  {n_docs:,} documents written to {corpus_path}")

    held_out_texts = load_held_out_texts(val_jsonl, HELD_OUT_SAMPLE_SIZE)
    print(f"  {len(held_out_texts):,} held-out documents for fertility measurement")

    results = []
    for vocab_size in VOCAB_SWEEP:
        output_prefix = repo_root / lang / "tokenizer" / "models" / f"{lang}_bpe_{vocab_size}"
        print(f"[{lang.upper()}] Training vocab_size={vocab_size:,}...")
        train_bpe_tokenizer(corpus_path, output_prefix, vocab_size)
        stats = measure_fertility(output_prefix.with_suffix(".model"), held_out_texts)
        print(
            f"  vocab={stats.vocab_size:,} fertility={stats.fertility:.3f} "
            f"unk_rate={stats.unk_rate:.4%} byte_fallback_rate={stats.byte_fallback_rate:.4%}"
        )
        results.append(stats)
    return results


def main() -> None:
    """
    Purpose: CLI entry point -- trains every swept vocab size for each
        requested language and prints a console summary. Doesn't write any
        report file itself -- see module docstring.
    Parameters: None (arguments are read from sys.argv via argparse).
    Return: None.
    """
    parser = argparse.ArgumentParser(description="Sweep BPE tokenizer vocab sizes for both languages and report fertility/UNK-rate.")
    parser.add_argument("--lang", nargs="+", choices=["hindi", "nepali"], default=["hindi", "nepali"])
    parser.add_argument("--limit-docs", type=int, default=None, help="Cap training-corpus documents per language (for a quick test run)")
    args = parser.parse_args()

    repo_root = get_repo_root()
    for lang in args.lang:
        sweep_language(repo_root, lang, args.limit_docs)


if __name__ == "__main__":
    main()
