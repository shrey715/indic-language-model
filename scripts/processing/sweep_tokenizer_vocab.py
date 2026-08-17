"""
sweep_tokenizer_vocab.py (scripts.processing)

Purpose: Cross-language tokenizer vocab sweep -- trains both Hindi and
Nepali BPE tokenizers at every size in scripts.processing.tokenizer.train.VOCAB_SWEEP
(the same grid for both languages, so the comparison is apples-to-apples),
using the shared training/measurement logic in scripts/processing/tokenizer/train.py
(docs/directive_phase1.md section 4, step 6), and writes a single combined
comparison report to report/phase1/tokenizer_sweep.md. Each language's own
<lang>/tokenizer/train_tokenizer.py --sweep does the same training for that
language alone; this script exists specifically to produce the
cross-language comparison table the deliverables checklist expects, not to
duplicate the training logic (both call the same shared functions).

The final vocab-size choice per language should be justified from this
report's fertility/UNK-rate numbers, not asserted upfront (directive
section 5).

Usage:
    uv run scripts/processing/sweep_tokenizer_vocab.py
    uv run scripts/processing/sweep_tokenizer_vocab.py --limit-docs 200000

Note: --lang writes the *entire* comparison report each run, not a per-
language section merge -- running `--lang hindi` and `--lang nepali` as two
separate parallel processes (rather than the default, both together) means
whichever finishes last overwrites the other's results in
report/phase1/tokenizer_sweep.md, even though both languages' trained .model
files are unaffected (only the report is clobbered). Confirmed hitting this
in practice; recovered by recomputing measure_fertility() against both
already-trained model sets and re-rendering, no retraining needed. Prefer
the default (both languages in one process) unless you specifically want
per-language parallelism and are prepared to regenerate the combined report
afterward.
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
from typing import List

from scripts.common.paths import get_repo_root
from scripts.processing.tokenizer.train import VOCAB_SWEEP, FertilityStats, extract_corpus_file, measure_fertility, train_bpe_tokenizer

HELD_OUT_SAMPLE_SIZE = 20_000


def load_held_out_texts(val_jsonl: Path, limit: int) -> List[str]:
    """
    Purpose: Load up to `limit` cleaned document texts from a val.jsonl
        split, for fertility/UNK-rate measurement.
    Parameters:
        val_jsonl: Path to <lang>/data/processed/val/val.jsonl.
        limit: Maximum documents to load.
    Return: List of cleaned document texts.
    """
    texts = []
    with open(val_jsonl, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            text = json.loads(line).get("text", "")
            if text:
                texts.append(text)
    return texts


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


def render_markdown(results_by_lang: dict[str, List[FertilityStats]]) -> str:
    """
    Purpose: Render the tokenizer-sweep comparison report.
    Parameters:
        results_by_lang: {language: [FertilityStats, ...]}, as produced by sweep_language.
    Return: Full Markdown document as a string.
    """
    lines = [
        "# Phase 1 Tokenizer Vocab Sweep",
        "",
        "Generated by `scripts/processing/sweep_tokenizer_vocab.py`. Each tokenizer is trained "
        "from scratch (BPE, byte-level fallback, `character_coverage=0.9995`) on that language's "
        "own cleaned training split -- no shared vocab between languages, no pretrained tokenizer "
        "(docs/directive_phase1.md section 1). Fertility and UNK-rate are measured on a held-out "
        "val-split sample disjoint from training.",
        "",
    ]
    for lang, results in results_by_lang.items():
        lines.append(f"## {lang.capitalize()}")
        lines.append("")
        lines.append("| Vocab size | Held-out words | Held-out tokens | Fertility (tokens/word) | UNK rate | Byte-fallback rate |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for s in results:
            lines.append(
                f"| {s.vocab_size:,} | {s.words:,} | {s.tokens:,} | {s.fertility:.3f} | "
                f"{s.unk_rate:.4%} | {s.byte_fallback_rate:.4%} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    """
    Purpose: CLI entry point -- sweeps both languages' vocab sizes and
        writes the comparison report.
    Parameters: None (arguments are read from sys.argv via argparse).
    Return: None.
    """
    parser = argparse.ArgumentParser(description="Sweep BPE tokenizer vocab sizes for both languages and report fertility/UNK-rate.")
    parser.add_argument("--lang", nargs="+", choices=["hindi", "nepali"], default=["hindi", "nepali"])
    parser.add_argument("--limit-docs", type=int, default=None, help="Cap training-corpus documents per language (for a quick test run)")
    args = parser.parse_args()

    repo_root = get_repo_root()
    results_by_lang = {}
    for lang in args.lang:
        results_by_lang[lang] = sweep_language(repo_root, lang, args.limit_docs)

    report_dir = repo_root / "report" / "phase1"
    report_dir.mkdir(parents=True, exist_ok=True)
    md_path = report_dir / "tokenizer_sweep.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_markdown(results_by_lang))
    print(f"\nWrote {md_path}")


if __name__ == "__main__":
    main()
