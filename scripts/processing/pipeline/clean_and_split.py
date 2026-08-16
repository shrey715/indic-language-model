"""
clean_and_split.py (scripts.processing.pipeline)

Purpose: Orchestrates the full Phase 1 corpus pipeline for one language (see
docs/directive_phase1.md section 4 and the project notes):

    raw sources (downloaded + manual)
      -> cleaning.quality_filters.clean_record  (NFC normalize, Devanagari-
                                                  only clean, heuristics,
                                                  prose-vs-list-shape check)
      -> perplexity.filter.PerplexityFilter     (reject fluency outliers,
                                                  e.g. garbled OCR/PDF
                                                  extraction)
      -> dedup.dedup.Deduplicator               (exact hash + MinHash/LSH near-dedup)
      -> deterministic 96/2/2 train/val/test split

Tracks manual-vs-downloaded word provenance at every stage so the >=20%
manual-token floor can be verified end to end, not just on the raw inputs
(see stats/corpus_stats.py, which reads this script's pipeline_stats.json output).

Three performance choices worth knowing about:
  - The clean + MinHash-compute step is CPU-bound and embarrassingly
    parallel per document, so it runs in a worker process pool
    (dedup.compute_minhash). The exact-hash/LSH insert step is inherently
    sequential (each new document must be checked against everything already
    accepted) and stays single-threaded on the main process, but it's cheap
    relative to MinHash computation.
  - The perplexity filter is fit once, up front, on a bounded sample (see
    perplexity.filter.build_calibrated_filter) -- it needs corpus-wide
    statistics to calibrate its threshold, so unlike cleaning it can't run
    per-document inside the worker pool independently of the others. Scoring
    a single document afterward is cheap (a handful of dict lookups per
    trigram), so it runs on the main process alongside the dedup check
    rather than needing its own worker-pool plumbing.
  - Train/val/test assignment is by hashing each document's cleaned text
    (see split_bucket) rather than collecting everything into memory and
    shuffling -- Sangraha alone is ~400M words per language, so this keeps
    memory bounded and lets output be streamed straight to disk.

Usage:
    uv run scripts/processing/pipeline/clean_and_split.py --lang nepali --limit 50000 --dry-run
    uv run scripts/processing/pipeline/clean_and_split.py --lang nepali
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import argparse
import hashlib
import json
import multiprocessing
import time
from collections import Counter
from dataclasses import asdict
from typing import Optional, Tuple

from scripts.common.paths import get_repo_root
from scripts.processing.common.records import Record, iter_all_sources
from scripts.processing.dedup.dedup import DEFAULT_NUM_PERM, DEFAULT_SHINGLE_SIZE, DEFAULT_THRESHOLD, Deduplicator, compute_minhash
from scripts.processing.perplexity.filter import DEFAULT_REJECT_PERCENTILE, build_calibrated_filter
from scripts.processing.cleaning.quality_filters import MIN_DEVANAGARI_RATIO, MIN_WORD_COUNT, clean_record

DEFAULT_VAL_FRAC = 0.02
DEFAULT_TEST_FRAC = 0.02
SPLIT_HASH_BUCKETS = 1_000_000


def split_bucket(text: str, val_frac: float, test_frac: float) -> str:
    """
    Purpose: Deterministically assign a document to train/val/test by
        hashing its cleaned text, avoiding holding the whole corpus in
        memory to shuffle.
    Parameters:
        text: Cleaned document text.
        val_frac: Target fraction of documents assigned to "val".
        test_frac: Target fraction of documents assigned to "test".
    Return: One of "train", "val", "test".
    """
    h = int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)
    frac = (h % SPLIT_HASH_BUCKETS) / SPLIT_HASH_BUCKETS
    if frac < val_frac:
        return "val"
    if frac < val_frac + test_frac:
        return "test"
    return "train"


def _prepare(
    raw: Record,
    min_words: int,
    min_devanagari_ratio: float,
    num_perm: int,
    shingle_size: int,
) -> Tuple[Record, Optional[Record], Optional[str], Optional[object]]:
    """
    Purpose: Worker-process function -- clean one raw Record and, if
        accepted, compute its MinHash. This is the CPU-heavy, parallelizable
        half of the pipeline; see run() for the sequential dedup/split half
        that consumes this function's output on the main process.
    Parameters:
        raw: Raw Record to clean.
        min_words: Passed through to quality_filters.clean_record.
        min_devanagari_ratio: Passed through to quality_filters.clean_record.
        num_perm: Passed through to dedup.compute_minhash.
        shingle_size: Passed through to dedup.compute_minhash.
    Return: (raw, cleaned_or_None, rejection_reason_or_None, minhash_or_None).
    """
    cleaned, reason = clean_record(raw, min_words=min_words, min_devanagari_ratio=min_devanagari_ratio)
    if cleaned is None:
        return raw, None, reason, None
    mh = compute_minhash(cleaned.text, num_perm=num_perm, shingle_size=shingle_size)
    return raw, cleaned, None, mh


def _prepare_star(args: Tuple) -> Tuple:
    """
    Purpose: Unpack a single argument tuple into _prepare()'s positional
        arguments -- multiprocessing.Pool.imap_unordered only maps over a
        single iterable, so the (record, config...) tuple built by run()'s
        source_iter() must be unpacked on the worker side.
    Parameters:
        args: Tuple of arguments matching _prepare()'s signature.
    Return: Same as _prepare().
    """
    return _prepare(*args)


def run(
    lang: str,
    repo_root: Path,
    min_words: int = MIN_WORD_COUNT,
    min_devanagari_ratio: float = MIN_DEVANAGARI_RATIO,
    num_perm: int = DEFAULT_NUM_PERM,
    threshold: float = DEFAULT_THRESHOLD,
    shingle_size: int = DEFAULT_SHINGLE_SIZE,
    val_frac: float = DEFAULT_VAL_FRAC,
    test_frac: float = DEFAULT_TEST_FRAC,
    reject_percentile: float = DEFAULT_REJECT_PERCENTILE,
    workers: int = 8,
    limit: Optional[int] = None,
    dry_run: bool = False,
) -> dict:
    """
    Purpose: Run the full clean -> perplexity-filter -> dedup -> split
        pipeline for one language, writing train/val/test jsonl files and a
        pipeline_stats.json summary (unless dry_run).
    Parameters:
        lang: Language name ("hindi" or "nepali").
        repo_root: Repository root path.
        min_words: Passed through to quality_filters.clean_record.
        min_devanagari_ratio: Passed through to quality_filters.clean_record.
        num_perm: Passed through to dedup.Deduplicator / dedup.compute_minhash.
        threshold: Near-dedup Jaccard threshold, passed to dedup.Deduplicator.
        shingle_size: Passed through to dedup.Deduplicator / dedup.compute_minhash.
        val_frac: Target fraction of kept documents assigned to "val".
        test_frac: Target fraction of kept documents assigned to "test".
        reject_percentile: Passed through to perplexity.filter.build_calibrated_filter.
        workers: Number of worker processes for the clean + MinHash-compute pool.
        limit: Optional cap on total raw records processed (for testing).
        dry_run: If True, compute everything but write no output files.
    Return: Stats dict (same content written to pipeline_stats.json).
    """
    proc_dir = repo_root / lang / "data" / "processed"
    out_files = {}
    if not dry_run:
        for split in ("train", "val", "test"):
            split_dir = proc_dir / split
            split_dir.mkdir(parents=True, exist_ok=True)
            out_files[split] = open(split_dir / f"{split}.jsonl", "w", encoding="utf-8")

    print(f"[{lang.upper()}] Fitting perplexity filter on trusted prose sources...")
    perp_filter = build_calibrated_filter(lang, repo_root, reject_percentile=reject_percentile)
    print(f"  vocab={len(perp_filter.model.unigram_counts):,} threshold(p{reject_percentile})={perp_filter.threshold:.1f}")

    dedup = Deduplicator(num_perm=num_perm, threshold=threshold, shingle_size=shingle_size)
    counts = {p: Counter() for p in ("downloaded", "manual")}
    rejection_reasons = Counter()
    split_counts = Counter()
    split_words = Counter()

    start = time.time()
    processed = 0

    def source_iter():
        """
        Purpose: Yield (record, config...) argument tuples for _prepare_star(),
            capped at limit if given.
        Parameters: None (closes over lang, repo_root, limit, min_words,
            min_devanagari_ratio, num_perm, shingle_size).
        Return: Generator of argument tuples.
        """
        for i, raw in enumerate(iter_all_sources(lang, repo_root)):
            if limit and i >= limit:
                return
            yield (raw, min_words, min_devanagari_ratio, num_perm, shingle_size)

    with multiprocessing.Pool(processes=workers) as pool:
        for raw, cleaned, reason, mh in pool.imap_unordered(_prepare_star, source_iter(), chunksize=200):
            prov = raw.provenance
            counts[prov]["seen"] += 1
            counts[prov]["words_seen"] += raw.word_count
            processed += 1

            if cleaned is None:
                counts[prov]["clean_rejected"] += 1
                rejection_reasons[reason] += 1
                continue

            is_high_perplexity, _ = perp_filter.is_high_perplexity(cleaned.text)
            if is_high_perplexity:
                counts[prov]["perplexity_rejected"] += 1
                rejection_reasons["high_perplexity"] += 1
                continue

            is_dup, _ = dedup.check_prepared(cleaned, mh)
            if is_dup:
                counts[prov]["dedup_rejected"] += 1
                continue

            counts[prov]["kept"] += 1
            counts[prov]["words_kept"] += cleaned.word_count
            bucket = split_bucket(cleaned.text, val_frac, test_frac)
            split_counts[bucket] += 1
            split_words[bucket] += cleaned.word_count
            split_counts[f"{bucket}_{prov}"] += 1
            split_words[f"{bucket}_{prov}"] += cleaned.word_count

            if not dry_run:
                out_files[bucket].write(json.dumps(asdict(cleaned), ensure_ascii=False) + "\n")

            if processed % 50_000 == 0:
                elapsed = time.time() - start
                rate = processed / elapsed if elapsed > 0 else 0
                print(f"  ... {processed:,} processed ({rate:.0f}/s) | kept: "
                      f"downloaded={counts['downloaded']['kept']:,} manual={counts['manual']['kept']:,}")

    if not dry_run:
        for f in out_files.values():
            f.close()

    total_words_kept = counts["downloaded"]["words_kept"] + counts["manual"]["words_kept"]
    manual_fraction = (counts["manual"]["words_kept"] / total_words_kept) if total_words_kept else 0.0

    stats = {
        "language": lang,
        "config": {
            "min_words": min_words,
            "min_devanagari_ratio": min_devanagari_ratio,
            "num_perm": num_perm,
            "near_dedup_threshold": threshold,
            "shingle_size": shingle_size,
            "val_frac": val_frac,
            "test_frac": test_frac,
            "perplexity_reject_percentile": reject_percentile,
            "perplexity_threshold": perp_filter.threshold,
        },
        "by_provenance": {p: dict(c) for p, c in counts.items()},
        "rejection_reasons": dict(rejection_reasons),
        "dedup_stats": dict(dedup.stats),
        "split_counts": dict(split_counts),
        "split_words": dict(split_words),
        "total_words_kept": total_words_kept,
        "manual_fraction": manual_fraction,
        "elapsed_seconds": time.time() - start,
    }

    if not dry_run:
        with open(proc_dir / "pipeline_stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\n[{lang.upper()}] clean_and_split finished in {stats['elapsed_seconds']:.0f}s")
    print(f"  downloaded: {counts['downloaded']['seen']:,} seen -> {counts['downloaded']['kept']:,} kept ({counts['downloaded']['words_kept']:,} words)")
    print(f"  manual:     {counts['manual']['seen']:,} seen -> {counts['manual']['kept']:,} kept ({counts['manual']['words_kept']:,} words)")
    print(f"  total kept words: {total_words_kept:,} | manual fraction: {manual_fraction:.1%}")
    print(f"  splits: train={split_counts['train']:,} val={split_counts['val']:,} test={split_counts['test']:,}")
    print(f"  perplexity_rejected: downloaded={counts['downloaded']['perplexity_rejected']:,} manual={counts['manual']['perplexity_rejected']:,}")
    if dedup.stats:
        print(f"  dedup: {dict(dedup.stats)}")

    return stats


def main() -> None:
    """
    Purpose: CLI entry point -- parses arguments and runs the full
        clean/dedup/split pipeline for one language.
    Parameters: None (arguments are read from sys.argv via argparse).
    Return: None.
    """
    parser = argparse.ArgumentParser(description="Clean, dedup, and split the raw corpus for one language.")
    parser.add_argument("--lang", required=True, choices=["hindi", "nepali"])
    parser.add_argument("--min-words", type=int, default=MIN_WORD_COUNT)
    parser.add_argument("--min-devanagari-ratio", type=float, default=MIN_DEVANAGARI_RATIO)
    parser.add_argument("--num-perm", type=int, default=DEFAULT_NUM_PERM)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--val-frac", type=float, default=DEFAULT_VAL_FRAC)
    parser.add_argument("--test-frac", type=float, default=DEFAULT_TEST_FRAC)
    parser.add_argument("--reject-percentile", type=float, default=DEFAULT_REJECT_PERCENTILE, help="Perplexity-filter rejection threshold, as a percentile of the trusted-source calibration distribution")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Cap total raw records processed (for testing)")
    parser.add_argument("--dry-run", action="store_true", help="Compute everything but write no output files")
    args = parser.parse_args()

    run(
        lang=args.lang,
        repo_root=get_repo_root(),
        min_words=args.min_words,
        min_devanagari_ratio=args.min_devanagari_ratio,
        num_perm=args.num_perm,
        threshold=args.threshold,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        reject_percentile=args.reject_percentile,
        workers=args.workers,
        limit=args.limit,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
