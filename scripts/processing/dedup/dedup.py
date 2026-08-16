"""
dedup.py (scripts.processing.dedup)

Purpose: Deduplication stage of the Phase 1 corpus pipeline
(docs/directive_phase1.md section 4): exact-hash dedup, then near-dedup via
MinHash/LSH over word 3-gram shingles at Jaccard ~0.8. Operates on
already-cleaned records (run quality_filters.clean_record first) and is
provenance-aware: a near-duplicate pair spanning "manual" and "downloaded" is
flagged separately, since a manual document that's just a near-copy of
something already in the downloaded set isn't actually adding anything
toward the >=20% manual-token floor.

Usage:
    uv run scripts/processing/dedup/dedup.py --lang nepali --dry-run --limit 50000
    python -c "from scripts.processing.dedup.dedup import Deduplicator"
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
from collections import Counter
from typing import Optional, Set, Tuple

from datasketch import MinHash, MinHashLSH

from scripts.common.paths import get_repo_root
from scripts.processing.common.records import Record, iter_all_sources
from scripts.processing.cleaning.quality_filters import clean_record

DEFAULT_NUM_PERM = 64
DEFAULT_THRESHOLD = 0.8
DEFAULT_SHINGLE_SIZE = 3


def shingles(text: str, n: int = DEFAULT_SHINGLE_SIZE) -> Set[str]:
    """
    Purpose: Build the set of word n-gram shingles used as MinHash input.
    Parameters:
        text: Cleaned document text.
        n: Shingle size in words.
    Return: Set of space-joined n-gram strings (falls back to the whole text as one shingle if it has fewer than n words).
    """
    words = text.split()
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def compute_minhash(text: str, num_perm: int = DEFAULT_NUM_PERM, shingle_size: int = DEFAULT_SHINGLE_SIZE) -> MinHash:
    """
    Purpose: Compute a document's MinHash signature. This is the CPU-heavy,
        embarrassingly-parallel part of dedup -- safe to run in a worker process
        (see clean_and_split.py, which parallelizes exactly this call).
    Parameters:
        text: Cleaned document text.
        num_perm: Number of MinHash permutations (signature length/precision trade-off).
        shingle_size: Shingle size in words, passed through to shingles().
    Return: MinHash signature for the document.
    """
    mh = MinHash(num_perm=num_perm)
    for sh in shingles(text, shingle_size):
        mh.update(sh.encode("utf-8"))
    return mh


class Deduplicator:
    """
    Purpose: Stateful exact + near-dedup filter. Call is_duplicate() (or
        check_prepared(), if the MinHash was already computed elsewhere) once
        per cleaned Record, in order.
    Parameters: N/A (class; see __init__).
    Return: N/A.
    """

    def __init__(
        self,
        num_perm: int = DEFAULT_NUM_PERM,
        threshold: float = DEFAULT_THRESHOLD,
        shingle_size: int = DEFAULT_SHINGLE_SIZE,
    ):
        """
        Purpose: Configure a fresh deduplicator with an empty exact-hash set and LSH index.
        Parameters:
            num_perm: Number of MinHash permutations, passed to the LSH index and to compute_minhash().
            threshold: Jaccard similarity threshold above which two documents count as near-duplicates.
            shingle_size: Shingle size in words, passed to compute_minhash().
        Return: None.
        """
        self.num_perm = num_perm
        self.shingle_size = shingle_size
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self._seen_hashes: Set[str] = set()
        self._next_id = 0
        self._id_provenance: dict[str, str] = {}
        self.stats = Counter()

    def _minhash(self, text: str) -> MinHash:
        """
        Purpose: Compute this instance's MinHash signature for one document's text.
        Parameters:
            text: Cleaned document text.
        Return: MinHash signature for the document.
        """
        return compute_minhash(text, num_perm=self.num_perm, shingle_size=self.shingle_size)

    def is_duplicate(self, record: Record) -> Tuple[bool, Optional[str]]:
        """
        Purpose: Check one cleaned Record against everything seen so far,
            computing its MinHash signature in-process.
        Parameters:
            record: Cleaned Record to check.
        Return: (is_duplicate, reason). If not a duplicate, the record is registered as seen.
        """
        return self.check_prepared(record, self._minhash(record.text))

    def check_prepared(self, record: Record, mh: MinHash) -> Tuple[bool, Optional[str]]:
        """
        Purpose: Same as is_duplicate(), but takes an already-computed
            MinHash. Lets a caller (e.g. clean_and_split.py) compute the
            expensive part (compute_minhash) in a worker process pool and
            only do the cheap, inherently-sequential part (exact-hash check +
            LSH query/insert) here on the main process, in document order.
        Parameters:
            record: Cleaned Record to check.
            mh: Precomputed MinHash signature for record.text.
        Return: (is_duplicate, reason). If not a duplicate, the record is registered as seen.
        """
        text_hash = hashlib.sha256(record.text.encode("utf-8")).hexdigest()
        if text_hash in self._seen_hashes:
            self.stats["exact_duplicate"] += 1
            return True, "exact_duplicate"

        matches = self.lsh.query(mh)
        if matches:
            self.stats["near_duplicate"] += 1
            if any(self._id_provenance.get(m) != record.provenance for m in matches):
                self.stats["cross_provenance_near_duplicate"] += 1
            return True, "near_duplicate"

        self._seen_hashes.add(text_hash)
        doc_id = f"d{self._next_id}"
        self._next_id += 1
        self._id_provenance[doc_id] = record.provenance
        self.lsh.insert(doc_id, mh)
        self.stats["kept"] += 1
        return False, None


def main() -> None:
    """
    Purpose: CLI entry point -- reports exact/near-duplicate counts for one
        language's cleaned corpus, without writing any output.
    Parameters: None (arguments are read from sys.argv via argparse).
    Return: None.
    """
    parser = argparse.ArgumentParser(
        description="Report dedup stats for a language's cleaned corpus (no writes)."
    )
    parser.add_argument("--lang", required=True, choices=["hindi", "nepali"])
    parser.add_argument("--limit", type=int, default=100_000, help="Cap records scanned (default 100k; a full pass over Sangraha-scale sources is slow to iterate on interactively)")
    parser.add_argument("--num-perm", type=int, default=DEFAULT_NUM_PERM)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--dry-run", action="store_true", help="No-op flag kept for symmetry with other scripts; this script never writes files.")
    args = parser.parse_args()

    repo_root = get_repo_root()
    dedup = Deduplicator(num_perm=args.num_perm, threshold=args.threshold)
    seen = 0

    for i, raw in enumerate(iter_all_sources(args.lang, repo_root)):
        if args.limit and i >= args.limit:
            break
        cleaned, reason = clean_record(raw)
        if cleaned is None:
            continue
        seen += 1
        dedup.is_duplicate(cleaned)
        if seen % 20_000 == 0:
            print(f"  ... {seen:,} cleaned records scanned")

    print(f"\n[{args.lang.upper()}] dedup stats over {seen:,} cleaned records:")
    for reason, count in dedup.stats.most_common():
        print(f"  {reason:<32} {count:>10,}")


if __name__ == "__main__":
    main()
