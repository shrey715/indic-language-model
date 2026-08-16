"""
extract.py (scripts.collection.wikipedia)

Purpose: CLI entry point orchestrating Wikimedia dump download + extraction
into the manual/self-collected corpus directory -- Wikipedia by default, or
any other sister project WIKI_DUMP_PATHS has an entry for (Wiktionary,
Wikibooks; see downloader.py's WIKI_DUMP_PATHS docstring for why they share
this same machinery rather than each getting its own copy). Downloading
(downloader.py) and wikitext parsing (wikitext_cleaner.py) are split into
their own modules; this file wires them together, applies the acceptance
filters (word count, Devanagari ratio), and writes the manual-corpus JSONL +
manifest.json + rejected.jsonl.

Features:
    - Downloads dumps via parallel Range-request segments with mirror
      fallback and resume support (see downloader.py's module docstring).
    - Streams and parses compressed .xml.bz2 dumps incrementally (low memory usage).
    - Cleans wikitext syntax via wikitext_cleaner.WikitextCleaner.
    - Filters redirects, non-mainspace articles, stubs, and low-Devanagari
      ratio pages.
    - Writes to <lang>/data/raw/manual/<project>_<lang>.jsonl and updates manifest.json.
    - Logs excluded/stub articles to <lang>/data/raw/manual/rejected.jsonl
      for filter-funnel reporting.

Usage:
    uv run scripts/collection/wikipedia/extract.py --lang hindi nepali
    uv run scripts/collection/wikipedia/extract.py --lang nepali --max-articles 500 --dry-run
    uv run scripts/collection/wikipedia/extract.py --lang nepali --project wiktionary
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
import logging
import re
import urllib.parse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from scripts.common.paths import get_repo_root
from scripts.collection.wikipedia.downloader import DEFAULT_CONNECTIONS, WIKI_DUMP_PATHS, download_dump, stream_wiki_articles
from scripts.collection.wikipedia.wikitext_cleaner import WikitextCleaner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("WikiExtractor")

# Wikimedia's own language subdomain code -- coincidentally identical to
# this project's "hindi"/"nepali" naming's first two letters, but kept as an
# explicit mapping (not derived by slicing) since that's a coincidence, not
# a rule other Wikimedia languages would follow.
WIKI_LANG_CODE = {"hindi": "hi", "nepali": "ne"}

DEVANAGARI_REGEX = re.compile(r"[ऀ-ॿ]")
MIN_DEVANAGARI_RATIO = 0.70
MIN_WORD_COUNT = 30


@dataclass
class WikiRecord:
    """
    Purpose: One accepted Wikipedia article, in the same manual-corpus
        record shape used across the pipeline (mirrors the fields
        downstream scripts, e.g. corpus_common.Record, expect).
    Parameters: N/A (dataclass; fields below double as constructor args).
    Return: N/A.
    """

    text: str
    url: str
    publisher: str
    published_at: str
    fetched_at: str
    language: str
    word_count: int
    collection_method: str = "wikimedia_dump_extractor"


def process_language(
    lang: str,
    repo_root: Path,
    project: str = "wikipedia",
    dump_path: Optional[Path] = None,
    max_articles: Optional[int] = None,
    target_words: Optional[int] = None,
    connections: int = DEFAULT_CONNECTIONS,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Purpose: Download (if needed) and extract one language's Wikimedia dump
        into the manual-corpus JSONL output, updating manifest.json.
    Parameters:
        lang: Language name ("hindi" or "nepali").
        repo_root: Repository root path.
        project: Wikimedia sister project to extract -- must have a
            (lang, project) entry in downloader.WIKI_DUMP_PATHS. Also
            becomes the record's `publisher` field and the output filename
            (<project>_<lang>.jsonl), so different projects for the same
            language never collide.
        dump_path: Optional path to an already-downloaded .xml.bz2 dump; if
            None, the dump is fetched to scripts/collection/cache/ (or reused if already cached there).
        max_articles: Optional cap on accepted articles (for testing).
        target_words: Optional word-count target to stop extraction early once reached.
        connections: Parallel Range-request connections, passed to download_dump.
        dry_run: If True, extract and report but write no output files.
    Return: Summary dict (source, publisher, language, rows_written, words_written, output_file, updated_at).
    """
    out_dir = repo_root / lang / "data" / "raw" / "manual"
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = repo_root / "scripts" / "collection" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if dump_path is None:
        path_suffix = WIKI_DUMP_PATHS[(lang, project)]
        dump_filename = path_suffix.split("/")[-1]
        dump_path = cache_dir / dump_filename
        if not dump_path.exists():
            download_dump(path_suffix, dump_path, connections=connections)
        else:
            logger.info(f"Using cached dump: {dump_path}")

    out_jsonl = out_dir / f"{project}_{lang}.jsonl"
    rejected_jsonl = out_dir / "rejected.jsonl"
    base_wiki_url = f"https://{WIKI_LANG_CODE[lang]}.{project}.org/wiki/"

    total_articles_seen = 0
    accepted_count = 0
    total_words = 0
    rejections_count = 0

    logger.info(f"Extracting articles from {dump_path.name} for {lang.upper()} (Dry-run: {dry_run})...")

    # out_jsonl is this (lang, project) pair's own exclusively-owned output
    # file, safe to refresh on every run. rejected.jsonl is NOT -- it's a
    # single shared log every manual-source collector appends to (see
    # scripts/collection/news/scrape.py, which only ever opens it "a" and
    # never unlinks it); deleting it here would silently wipe out every
    # other source's already-logged rejections, not just this run's.
    if not dry_run and out_jsonl.exists():
        out_jsonl.unlink()

    out_f = open(out_jsonl, "a", encoding="utf-8") if not dry_run else None
    rej_f = open(rejected_jsonl, "a", encoding="utf-8") if not dry_run else None

    try:
        for article in stream_wiki_articles(dump_path):
            total_articles_seen += 1
            raw_text = article["raw_text"]
            title = article["title"]

            if WikitextCleaner.REDIRECT_PATTERNS.search(raw_text[:200]):
                continue

            cleaned_text = WikitextCleaner.clean(raw_text)
            words = cleaned_text.split()
            word_count = len(words)

            if word_count < MIN_WORD_COUNT:
                rejections_count += 1
                if rej_f:
                    rej_f.write(json.dumps({
                        "title": title,
                        "publisher": project,
                        "language": lang,
                        "reason": "word_count_below_threshold",
                        "details": {"word_count": word_count, "min_required": MIN_WORD_COUNT},
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }, ensure_ascii=False) + "\n")
                continue

            non_spaces = [c for c in cleaned_text if not c.isspace()]
            dev_ratio = len(DEVANAGARI_REGEX.findall(cleaned_text)) / max(len(non_spaces), 1)
            if dev_ratio < MIN_DEVANAGARI_RATIO:
                rejections_count += 1
                if rej_f:
                    rej_f.write(json.dumps({
                        "title": title,
                        "publisher": project,
                        "language": lang,
                        "reason": "low_devanagari_ratio",
                        "details": {"devanagari_ratio": round(dev_ratio, 4), "min_required": MIN_DEVANAGARI_RATIO},
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }, ensure_ascii=False) + "\n")
                continue

            article_url = f"{base_wiki_url}{urllib.parse.quote(title.replace(' ', '_'))}"
            record = WikiRecord(
                text=f"{title}\n\n{cleaned_text}",
                url=article_url,
                publisher=project,
                published_at=article["timestamp"] or datetime.now(timezone.utc).isoformat(),
                fetched_at=datetime.now(timezone.utc).isoformat(),
                language=lang,
                word_count=word_count,
            )

            accepted_count += 1
            total_words += word_count

            if out_f:
                out_f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

            if accepted_count % 10_000 == 0:
                logger.info(f"  ... accepted {accepted_count:,} articles ({total_words:,} words)")
                if out_f:
                    out_f.flush()
                if rej_f:
                    rej_f.flush()

            if max_articles and accepted_count >= max_articles:
                break
            if target_words and total_words >= target_words:
                logger.info(f"  ... reached target of {target_words:,} words, stopping early")
                break
    finally:
        if out_f:
            out_f.close()
        if rej_f:
            rej_f.close()

    logger.info(
        f"[{lang.upper()}] [{project}] Finished: {accepted_count:,} accepted | {total_words:,} words | {rejections_count:,} filtered"
    )

    summary = {
        "source": f"{project}_dump",
        "publisher": project,
        "language": lang,
        "rows_written": accepted_count,
        "words_written": total_words,
        "output_file": str(out_jsonl.relative_to(repo_root)) if not dry_run else None,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    if not dry_run and accepted_count > 0:
        manifest_path = out_dir / "manifest.json"
        existing_manifest = []
        if manifest_path.exists():
            try:
                with open(manifest_path, "r", encoding="utf-8") as mf:
                    existing_manifest = json.load(mf)
            except Exception:
                existing_manifest = []

        filtered_manifest = [entry for entry in existing_manifest if entry.get("publisher") != project]
        filtered_manifest.append(summary)

        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump(filtered_manifest, mf, ensure_ascii=False, indent=2)
        logger.info(f"Updated manifest at {manifest_path}")

    return summary


def main() -> None:
    """
    Purpose: CLI entry point -- parses arguments and downloads/extracts
        Wikimedia dumps for each requested (language, project) combination.
    Parameters: None (arguments are read from sys.argv via argparse).
    Return: None.
    """
    parser = argparse.ArgumentParser(description="Download and process Wikimedia dumps for Indic LMs.")
    parser.add_argument(
        "--lang",
        nargs="+",
        choices=["hindi", "nepali"],
        default=["hindi", "nepali"],
        help="Language(s) to process",
    )
    parser.add_argument(
        "--project",
        default="wikipedia",
        choices=["wikipedia", "wiktionary", "wikibooks"],
        help="Wikimedia sister project to extract (default: wikipedia). Must have a (lang, project) entry in downloader.WIKI_DUMP_PATHS.",
    )
    parser.add_argument(
        "--dump-path",
        type=Path,
        default=None,
        help="Path to an existing local .xml.bz2 dump file (optional)",
    )
    parser.add_argument(
        "--max-articles",
        type=int,
        default=None,
        help="Maximum number of articles to extract per language (useful for testing)",
    )
    parser.add_argument(
        "--target-words",
        type=int,
        default=None,
        help="Stop extraction early once this many accepted words are collected (per language)",
    )
    parser.add_argument(
        "--connections",
        type=int,
        default=DEFAULT_CONNECTIONS,
        help=f"Parallel Range-request connections for downloading the dump (default: {DEFAULT_CONNECTIONS})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run without writing final JSONL and manifest files",
    )
    args = parser.parse_args()

    repo_root = get_repo_root()

    for lang in args.lang:
        process_language(
            lang=lang,
            repo_root=repo_root,
            project=args.project,
            dump_path=args.dump_path,
            max_articles=args.max_articles,
            target_words=args.target_words,
            connections=args.connections,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
