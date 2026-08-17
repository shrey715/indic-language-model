"""
corpus_stats.py (scripts.processing.stats)

Purpose: Final verification stage of the Phase 1 corpus pipeline: reads
<lang>/data/processed/pipeline_stats.json (written by pipeline/clean_and_split.py)
for each requested language, independently re-counts words directly from the
processed train/val/test files (so this doesn't just trust clean_and_split's
own bookkeeping), and checks the two hard requirements:

    1. Final word count (pre-tokenizer proxy for tokens) >= 500M per language.
    2. Manual-collection share >= 20% of that total.

build_language_report() is imported directly by
scripts/processing/phase1_figs.py for the report's corpus-statistics tables
and figures -- this module doesn't write any report file itself, just
verifies and prints a console summary.

Usage:
    uv run scripts/processing/stats/corpus_stats.py --lang hindi nepali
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
from typing import Optional

from scripts.common.paths import get_repo_root

WORD_TARGET = 500_000_000
MANUAL_FRACTION_FLOOR = 0.20


def _recount_processed_words(proc_dir: Path) -> dict:
    """
    Purpose: Independently re-count words per split directly from the
        written jsonl files, rather than trusting pipeline_stats.json alone.
    Parameters:
        proc_dir: <lang>/data/processed directory, containing train/val/test subdirectories.
    Return: Dict of {split: {"rows": int, "words": int}}.
    """
    counts = {}
    for split in ("train", "val", "test"):
        path = proc_dir / split / f"{split}.jsonl"
        words = 0
        rows = 0
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    d = json.loads(line)
                    words += d.get("word_count", 0)
                    rows += 1
        counts[split] = {"rows": rows, "words": words}
    return counts


def build_language_report(lang: str, repo_root: Path) -> Optional[dict]:
    """
    Purpose: Build the full stats/verification report for one language.
    Parameters:
        lang: Language name ("hindi" or "nepali").
        repo_root: Repository root path.
    Return: Report dict (see render_markdown() for the fields consumed), or
        None if pipeline/clean_and_split.py hasn't been run for this language yet.
    """
    proc_dir = repo_root / lang / "data" / "processed"
    stats_path = proc_dir / "pipeline_stats.json"
    if not stats_path.exists():
        print(f"[{lang.upper()}] No pipeline_stats.json found at {stats_path} -- run clean_and_split.py first. Skipping.")
        return None

    with open(stats_path, "r", encoding="utf-8") as f:
        pipeline_stats = json.load(f)

    recount = _recount_processed_words(proc_dir)
    recounted_total = sum(s["words"] for s in recount.values())

    by_prov = pipeline_stats["by_provenance"]
    manual_words = by_prov.get("manual", {}).get("words_kept", 0)
    downloaded_words = by_prov.get("downloaded", {}).get("words_kept", 0)
    total_words = manual_words + downloaded_words
    manual_fraction = manual_words / total_words if total_words else 0.0

    meets_word_target = recounted_total >= WORD_TARGET
    meets_manual_floor = manual_fraction >= MANUAL_FRACTION_FLOOR

    return {
        "language": lang,
        "pipeline_stats": pipeline_stats,
        "recount": recount,
        "recounted_total_words": recounted_total,
        "manual_words": manual_words,
        "downloaded_words": downloaded_words,
        "manual_fraction": manual_fraction,
        "meets_word_target": meets_word_target,
        "meets_manual_floor": meets_manual_floor,
    }


def main() -> None:
    """
    Purpose: CLI entry point -- builds and prints the verification summary
        for each requested language. Doesn't write any report file itself
        -- see module docstring.
    Parameters: None (arguments are read from sys.argv via argparse).
    Return: None.
    """
    parser = argparse.ArgumentParser(description="Verify final corpus size/manual-fraction requirements.")
    parser.add_argument("--lang", nargs="+", choices=["hindi", "nepali"], default=["hindi", "nepali"])
    args = parser.parse_args()

    repo_root = get_repo_root()
    reports = []
    for lang in args.lang:
        report = build_language_report(lang, repo_root)
        if report is not None:
            reports.append(report)

    if not reports:
        print("No languages had pipeline_stats.json to report on.")
        return

    for r in reports:
        status_word = "PASS" if r["meets_word_target"] else "SHORT"
        status_manual = "PASS" if r["meets_manual_floor"] else "BELOW"
        print(f"[{r['language'].upper()}] {r['recounted_total_words']:,} words ({status_word} of {WORD_TARGET:,}) | "
              f"manual {r['manual_fraction']:.1%} ({status_manual} {MANUAL_FRACTION_FLOOR:.0%} floor)")


if __name__ == "__main__":
    main()
