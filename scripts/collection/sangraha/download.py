"""
download.py (scripts.collection.sangraha)

Purpose: Handle the automated/ready-made data collection portion of the
assignment. Pulls AI4Bharat Sangraha data for both Hindi and Nepali, writing
it into the project's per-language raw/downloaded directory structure along
with a manifest.json (tracking source, tier, sub-source types, row/word/byte
counts) so the Phase 1 corpus-statistics report can be built directly from
it.

Data Cutoff Note: Sangraha's last-updated timestamp on Hugging Face confirms
it only contains pre-March 2025 data -- no risk of later data leaking in.

Design notes:
- Only the "verified" tier is pulled by default, since that is the
  human-verified, non-machine-translated tier we've chosen as the primary
  source (see docs/directive_phase1.md).
- The "unverified" tier can be pulled with --tiers verified unverified, but
  is meant to be used only as a fallback if verified + manual scraping falls
  short of the word target.
- The "synthetic" tier (machine-translated) is deliberately never exposed as
  an option here -- it is excluded by design, not just by default.
- Sangraha's rows carry a `type` sub-source tag (web/pdf/speech). By default
  we only pull `web` -- `pdf` rows are OCR output and more likely to contain
  garbled/artifacted text, and `web` alone is ~92% of the verified corpus for
  both languages anyway (see notebooks/explore_data.ipynb section 4).
- Sizing is done in raw WORDS, not tokens: the assignment requires choosing
  vocab size (and therefore fertility) from an actual sweep on held-out text,
  not asserting a number up front, so --target-words lets you stop a pull
  once real streamed word count clears a target -- see
  notebooks/explore_data.ipynb section 5 for the sampling that picked
  reasonable target values.

Usage:
    uv run scripts/collection/sangraha/download.py --lang hindi
    uv run scripts/collection/sangraha/download.py --lang nepali --tiers verified unverified
    uv run scripts/collection/sangraha/download.py --lang hindi nepali --target-words 550000000
    uv run scripts/collection/sangraha/download.py --lang hindi nepali --types web pdf
    uv run scripts/collection/sangraha/download.py --lang hindi nepali --dry-run --target-words 550000000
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
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from typing import Iterable

import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import HfApi, HfFileSystem

from scripts.common.paths import get_repo_root

# ---------------------------------------------------------------------------
# Language <-> Sangraha language-code mapping.
# Sangraha's HF repo uses ISO-639-3-ish folder names that don't always match
# the two-letter codes used elsewhere in this project (e.g. Nepali is "nep",
# not "ne" or "npi"). Keep this mapping centralized so a wrong folder name
# only needs fixing in one place.
# ---------------------------------------------------------------------------
LANGUAGE_CODES = {
    "hindi": "hin",
    "nepali": "nep",
}

VALID_TIERS = ("verified", "unverified")  # "synthetic" intentionally excluded
VALID_TYPES = ("web", "pdf", "speech")
DEFAULT_TYPES = ("web",)
REPO_ID = "ai4bharat/sangraha"


@dataclass
class SourceRecord:
    """
    Purpose: One manifest entry describing a single (language, tier) pull.
    Parameters: N/A (dataclass; fields below double as constructor args).
    Return: N/A.
    """

    source: str
    language: str
    sangraha_code: str
    tier: str
    types: list[str]
    rows_written: int
    words_written: int
    bytes_written: int
    output_file: str
    fetched_at: str


def get_output_dir(lang: str, repo_root: Path) -> Path:
    """
    Purpose: Resolve (and create if missing) the per-language raw/downloaded output directory.
    Parameters:
        lang: Language name ("hindi" or "nepali").
        repo_root: Repository root path.
    Return: Path to <repo_root>/<lang>/data/raw/downloaded, created if it didn't already exist.
    """
    out_dir = repo_root / lang / "data" / "raw" / "downloaded"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def load_manifest(out_dir: Path) -> list[dict]:
    """
    Purpose: Load the existing manifest.json for a language's output directory, if present.
    Parameters:
        out_dir: Directory expected to contain manifest.json.
    Return: List of manifest entry dicts, or an empty list if no manifest exists yet.
    """
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_manifest(out_dir: Path, entries: list[dict]) -> None:
    """
    Purpose: Write the manifest.json for a language's output directory.
    Parameters:
        out_dir: Directory to write manifest.json into.
        entries: Full list of manifest entry dicts to persist.
    Return: None.
    """
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)


def _types_tag(types: tuple[str, ...] | None) -> str:
    """
    Purpose: Build a filename-safe tag summarizing which sub-source types are included in a pull.
    Parameters:
        types: Tuple of sub-source type names (e.g. ("web",)), or None for "all types".
    Return: Tag string, e.g. "web", "web+pdf", or "all".
    """
    if types is None:
        return "all"
    return "+".join(sorted(types))


class SangrahaDownloader:
    """
    Purpose: Fetch one (language, tier) slice of Sangraha and write it to disk.
    Parameters: N/A (class; see __init__).
    Return: N/A.
    """

    def __init__(
        self,
        lang: str,
        repo_root: Path,
        max_rows: int | None = None,
        types: tuple[str, ...] | None = DEFAULT_TYPES,
    ):
        """
        Purpose: Configure a downloader for one language across (tier, type) pulls.
        Parameters:
            lang: Language name ("hindi" or "nepali").
            repo_root: Repository root path.
            max_rows: Optional hard cap on rows written per tier (also usable as a
                safety cap alongside target_words).
            types: Sub-source types to include (e.g. ("web",)); None means include
                every type (web/pdf/speech).
        Return: None.
        """
        if lang not in LANGUAGE_CODES:
            raise ValueError(
                f"Unsupported language '{lang}'. Choose from {list(LANGUAGE_CODES)}."
            )
        if types is not None:
            invalid = set(types) - set(VALID_TYPES)
            if invalid:
                raise ValueError(f"Invalid type(s) {sorted(invalid)}. Choose from {VALID_TYPES}.")
        self.lang = lang
        self.sangraha_code = LANGUAGE_CODES[lang]
        self.repo_root = repo_root
        self.max_rows = max_rows
        self.types = types

    def _stream_rows(self, tier: str) -> Iterable[dict]:
        """
        Purpose: Stream rows for this language/tier, filtered by self.types, without
            loading the full split into memory -- Sangraha's verified/unverified
            splits are multi-GB, so streaming keeps this usable on a laptop.
        Parameters:
            tier: Sangraha tier to stream ("verified" or "unverified").
        Return: Iterable of row dicts matching self.types.
        """
        data_dir = f"{tier}/{self.sangraha_code}"
        dataset = load_dataset(
            REPO_ID,
            data_dir=data_dir,
            split="train",
            streaming=True,
        )
        for row in dataset:
            if self.types is not None and row.get("type") not in self.types:
                continue
            yield row

    def _list_parquet_files(self, tier: str):
        """
        Purpose: List parquet shard files (and their compressed size on the Hub) for
            this language/tier via the Hub API -- metadata only, no data download.
        Parameters:
            tier: Sangraha tier to list ("verified" or "unverified").
        Return: List of HfApi sibling file objects for this (language, tier)'s parquet shards.
        """
        data_dir = f"{tier}/{self.sangraha_code}"
        api = HfApi()
        info = api.dataset_info(REPO_ID, files_metadata=True)
        files = [
            s for s in (info.siblings or [])
            if s.rfilename.startswith(f"{data_dir}/") and s.rfilename.endswith(".parquet")
        ]
        if not files:
            raise ValueError(f"No parquet files found for '{data_dir}' in {REPO_ID}.")
        return files

    def _type_filtered_row_count(self, tier: str, files) -> int:
        """
        Purpose: Compute the exact row count matching self.types by reading only the
            'type' column (parquet is columnar, so this skips the much heavier
            'text' column entirely) across every shard in parallel -- cheap
            compared to a full data download.
        Parameters:
            tier: Sangraha tier being counted ("verified" or "unverified").
            files: Parquet shard file list, as returned by _list_parquet_files.
        Return: Total row count across all shards matching self.types (or all rows if self.types is None).
        """
        fs = HfFileSystem()

        if self.types is None:
            def _row_count(rfilename: str) -> int:
                """
                Purpose: Read one parquet shard's row count from its metadata (no data read).
                Parameters:
                    rfilename: Shard path relative to the dataset repo.
                Return: Row count for that shard.
                """
                return pq.ParquetFile(f"hf://datasets/{REPO_ID}/{rfilename}", filesystem=fs).metadata.num_rows

            with ThreadPoolExecutor(max_workers=16) as pool:
                return sum(pool.map(_row_count, (f.rfilename for f in files)))

        def _count_one(rfilename: str) -> int:
            """
            Purpose: Count rows in one parquet shard whose 'type' column matches self.types.
            Parameters:
                rfilename: Shard path relative to the dataset repo.
            Return: Matching row count for that shard.
            """
            tbl = pq.read_table(f"hf://datasets/{REPO_ID}/{rfilename}", columns=["type"], filesystem=fs)
            return sum(1 for t in tbl.column("type").to_pylist() if t in self.types)

        with ThreadPoolExecutor(max_workers=16) as pool:
            return sum(pool.map(_count_one, (f.rfilename for f in files)))

    def estimate_tier(self, tier: str, sample_rows: int, target_words: int | None = None) -> dict:
        """
        Purpose: Estimate the on-disk size (and word count) of the output .txt file
            for this (language, tier, types) without downloading the full split.
            Exact matching-type row counts come from _type_filtered_row_count;
            average words/bytes per row is estimated by streaming a small
            type-filtered sample through the same strip/replace/encode logic
            download_tier uses, then extrapolated across the exact row count.
        Parameters:
            tier: Sangraha tier to estimate ("verified" or "unverified").
            sample_rows: Number of matching rows to sample for the words/bytes-per-row average.
            target_words: Optional word-count target; if given, also reports the
                rows/GB needed to reach it.
        Return: Dict of estimate fields (total_rows, avg_words_per_row,
            avg_bytes_per_row, estimated_output_bytes, estimated_total_words,
            compressed_bytes_on_hub, and, if target_words was given,
            rows_needed_for_target_words / gb_needed_for_target_words).
        """
        if tier not in VALID_TIERS:
            raise ValueError(
                f"Tier '{tier}' is not permitted. Allowed tiers: {VALID_TIERS}. "
                "The synthetic (machine-translated) tier is excluded by design."
            )

        types_tag = _types_tag(self.types)
        print(f"[{self.lang}] Estimating Sangraha '{tier}' ({self.sangraha_code}, types={types_tag})...")

        files = self._list_parquet_files(tier)
        compressed_bytes = sum(f.size or 0 for f in files)
        total_rows = self._type_filtered_row_count(tier, files)

        sampled_rows = 0
        sampled_words = 0
        sampled_bytes = 0
        for row in self._stream_rows(tier):
            if sampled_rows >= sample_rows:
                break
            text = (row.get("text") or "").strip()
            if not text:
                continue
            sampled_words += len(text.split())
            sampled_bytes += len(text.replace("\n", " ").encode("utf-8"))
            sampled_rows += 1

        avg_words_per_row = sampled_words / sampled_rows if sampled_rows else 0.0
        avg_bytes_per_row = sampled_bytes / sampled_rows if sampled_rows else 0.0
        estimated_output_bytes = avg_bytes_per_row * total_rows
        estimated_total_words = avg_words_per_row * total_rows

        print(f"[{self.lang}] '{tier}' (types={types_tag}): {total_rows:,} matching rows "
              f"across {len(files)} parquet files ({compressed_bytes / 1e9:.2f} GB compressed on the Hub)")
        print(f"[{self.lang}] '{tier}' (types={types_tag}): sampled {sampled_rows:,} rows, "
              f"avg {avg_words_per_row:.1f} words/row, avg {avg_bytes_per_row:.1f} bytes/row -> "
              f"estimated output ~{estimated_output_bytes / 1e9:.2f} GB, "
              f"~{estimated_total_words / 1e6:.1f}M words if pulled in full "
              f"as sangraha_{tier}_{types_tag}_{self.lang}.txt")

        result = {
            "language": self.lang,
            "tier": tier,
            "types": list(self.types) if self.types else None,
            "total_rows": total_rows,
            "sampled_rows": sampled_rows,
            "avg_words_per_row": avg_words_per_row,
            "avg_bytes_per_row": avg_bytes_per_row,
            "estimated_output_bytes": estimated_output_bytes,
            "estimated_total_words": estimated_total_words,
            "compressed_bytes_on_hub": compressed_bytes,
        }

        if target_words is not None and avg_words_per_row > 0:
            rows_needed = target_words / avg_words_per_row
            gb_needed = rows_needed * avg_bytes_per_row / 1e9
            print(f"[{self.lang}] '{tier}' (types={types_tag}): ~{int(rows_needed):,} rows needed "
                  f"for {target_words / 1e6:.0f}M words (~{gb_needed:.2f} GB)")
            result["rows_needed_for_target_words"] = rows_needed
            result["gb_needed_for_target_words"] = gb_needed

        return result

    def download_tier(self, tier: str, target_words: int | None = None) -> SourceRecord:
        """
        Purpose: Stream and write one (language, tier)'s matching-type rows to a
            flat .txt file (one document per line), stopping at self.max_rows
            and/or target_words, whichever comes first.
        Parameters:
            tier: Sangraha tier to download ("verified" or "unverified").
            target_words: Optional word-count target to stop at.
        Return: SourceRecord describing the completed pull (row/word/byte counts, output path).
        """
        if tier not in VALID_TIERS:
            raise ValueError(
                f"Tier '{tier}' is not permitted. Allowed tiers: {VALID_TIERS}. "
                "The synthetic (machine-translated) tier is excluded by design."
            )

        types_tag = _types_tag(self.types)
        out_dir = get_output_dir(self.lang, self.repo_root)
        out_file = out_dir / f"sangraha_{tier}_{types_tag}_{self.lang}.txt"
        rows_written = 0
        words_written = 0
        bytes_written = 0

        print(f"[{self.lang}] Downloading Sangraha '{tier}' (types={types_tag}) "
              f"({self.sangraha_code}) -> {out_file}"
              + (f" (target: {target_words / 1e6:.0f}M words)" if target_words else ""))

        with open(out_file, "w", encoding="utf-8") as f:
            for row in self._stream_rows(tier):
                text = (row.get("text") or "").strip()
                if not text:
                    continue

                f.write(text.replace("\n", " ") + "\n")
                rows_written += 1
                words_written += len(text.split())
                bytes_written += len(text.encode("utf-8"))

                if rows_written % 50_000 == 0:
                    print(f"  ...{rows_written:,} rows / {words_written:,} words written so far")

                if self.max_rows is not None and rows_written >= self.max_rows:
                    print(f"  reached --max-rows cap ({self.max_rows:,})")
                    break
                if target_words is not None and words_written >= target_words:
                    print(f"  reached --target-words target ({target_words:,})")
                    break

        print(f"[{self.lang}] Done: {rows_written:,} rows, {words_written:,} words, "
              f"{bytes_written / 1e6:.1f} MB -> {out_file.name}")

        return SourceRecord(
            source=f"sangraha_{tier}_{types_tag}",
            language=self.lang,
            sangraha_code=self.sangraha_code,
            tier=tier,
            types=list(self.types) if self.types else [],
            rows_written=rows_written,
            words_written=words_written,
            bytes_written=bytes_written,
            output_file=str(out_file.relative_to(self.repo_root)),
            fetched_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        )

    def run(self, tiers: list[str], target_words: int | None = None) -> list[SourceRecord]:
        """
        Purpose: Download every requested tier for this language, in order.
        Parameters:
            tiers: List of Sangraha tiers to download.
            target_words: Optional word-count target applied to each tier.
        Return: List of SourceRecord, one per tier.
        """
        records = []
        for tier in tiers:
            record = self.download_tier(tier, target_words=target_words)
            records.append(record)
        return records

    def run_dry(self, tiers: list[str], sample_rows: int, target_words: int | None = None) -> list[dict]:
        """
        Purpose: Estimate every requested tier for this language, in order, without downloading.
        Parameters:
            tiers: List of Sangraha tiers to estimate.
            sample_rows: Rows to sample per tier for the words/bytes-per-row average.
            target_words: Optional word-count target applied to each tier's estimate.
        Return: List of estimate dicts, one per tier (see estimate_tier's Return).
        """
        return [self.estimate_tier(tier, sample_rows, target_words=target_words) for tier in tiers]


def main():
    """
    Purpose: CLI entry point -- parses arguments and runs either a dry-run size
        estimate or a real download across the requested languages/tiers/types.
    Parameters: None (arguments are read from sys.argv via argparse).
    Return: None.
    """
    parser = argparse.ArgumentParser(
        description="Download AI4Bharat Sangraha data for Hindi and/or Nepali."
    )
    parser.add_argument(
        "--lang",
        nargs="+",
        choices=list(LANGUAGE_CODES.keys()),
        required=True,
        help="One or more languages to download (hindi, nepali).",
    )
    parser.add_argument(
        "--tiers",
        nargs="+",
        choices=list(VALID_TIERS),
        default=["verified"],
        help="Sangraha tiers to pull. Default: verified only. "
             "'synthetic' is never available here by design.",
    )
    parser.add_argument(
        "--types",
        nargs="+",
        choices=list(VALID_TYPES),
        default=list(DEFAULT_TYPES),
        help="Sangraha sub-source types to pull. Default: web only (pdf rows are "
             "OCR output and more likely to be artifacted; web is ~92%% of the "
             "verified corpus for both languages anyway). Pass e.g. "
             "--types web pdf speech to include everything.",
    )
    parser.add_argument(
        "--target-words",
        type=int,
        default=None,
        help="Stop pulling once streamed word count for a (language, tier) reaches "
             "this many words. Measures real words as it streams rather than "
             "assuming a fertility/tokens-per-word number up front. Can be combined "
             "with --max-rows as a hard safety cap.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional cap on rows pulled per (language, tier), useful for "
             "a quick smoke test before committing to a full download, or as a "
             "hard safety cap alongside --target-words.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Estimate output .txt size per (language, tier) without downloading "
             "or writing anything. Uses a columnar 'type'-column read for exact "
             "matching-type row counts and a small streamed sample to estimate "
             "words/bytes per row.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=5000,
        help="Rows to stream-sample per (language, tier) when estimating "
             "words/bytes per row in --dry-run mode. Default: 5000.",
    )
    args = parser.parse_args()

    repo_root = get_repo_root()
    types = tuple(args.types) if args.types else None

    if args.dry_run:
        all_estimates = []
        for lang in args.lang:
            downloader = SangrahaDownloader(lang, repo_root, types=types)
            all_estimates.extend(downloader.run_dry(args.tiers, args.sample_rows, target_words=args.target_words))

        total_bytes = sum(e["estimated_output_bytes"] for e in all_estimates)
        total_words = sum(e["estimated_total_words"] for e in all_estimates)
        print(f"Estimated total output for {', '.join(args.lang)} "
              f"({', '.join(args.tiers)}, types={_types_tag(types)}): "
              f"{total_bytes / 1e9:.2f} GB, ~{total_words / 1e6:.1f}M words if pulled in full\n"
              "(No files were downloaded or written -- this is a size estimate only.)")
        return

    for lang in args.lang:
        downloader = SangrahaDownloader(lang, repo_root, max_rows=args.max_rows, types=types)
        new_records = downloader.run(args.tiers, target_words=args.target_words)

        out_dir = get_output_dir(lang, repo_root)
        manifest = load_manifest(out_dir)
        manifest.extend(asdict(r) for r in new_records)
        save_manifest(out_dir, manifest)
        print(f"[{lang}] Manifest updated: {out_dir / 'manifest.json'}\n")


if __name__ == "__main__":
    main()
