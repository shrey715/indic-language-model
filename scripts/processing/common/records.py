"""
records.py (scripts.processing.common)

Purpose: Shared data model and I/O helpers used across the Phase 1 cleaning
pipeline (cleaning/quality_filters.py, dedup/dedup.py, pipeline/clean_and_split.py,
stats/corpus_stats.py) so every stage agrees on how raw downloaded/manual
sources are loaded and how a cleaned record is represented. See
docs/directive_phase1.md section 4.

Layout assumed on disk (per-language, both already produced by
scripts/collection/sangraha/download.py and
scripts/collection/wikipedia/extract.py / scripts/collection/news/scrape.py):
    <lang>/data/raw/downloaded/*.txt    -- one document per line, no per-row metadata
    <lang>/data/raw/manual/*.jsonl      -- one JSON record per line (text/url/publisher/...),
                                           excluding rejected.jsonl and manifest.json

Usage:
    from scripts.processing.common.records import Record, iter_all_sources
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Optional


@dataclass
class Record:
    """
    Purpose: One document flowing through the cleaning pipeline, from raw
        source through cleaning, dedup, and final split assignment.
    Parameters: N/A (dataclass; fields below double as constructor args).
        provenance is one of "downloaded" or "manual"; source is a free-form
        origin tag, e.g. "sangraha_verified_web_nepali", "wikipedia", "onlinekhabar".
    Return: N/A.
    """

    text: str
    language: str
    provenance: str
    source: str
    word_count: int = 0
    url: Optional[str] = None
    published_at: Optional[str] = None

    def __post_init__(self) -> None:
        """
        Purpose: Backfill word_count from text when the caller didn't already know it.
        Parameters: None (operates on self).
        Return: None.
        """
        if not self.word_count:
            self.word_count = len(self.text.split())


def iter_downloaded(lang: str, repo_root: Path) -> Generator[Record, None, None]:
    """
    Purpose: Stream Records from every <lang>/data/raw/downloaded/*.txt file
        (one document per line, no per-row metadata).
    Parameters:
        lang: Language name ("hindi" or "nepali").
        repo_root: Repository root path.
    Return: Generator of Record, tagged provenance="downloaded".
    """
    downloaded_dir = repo_root / lang / "data" / "raw" / "downloaded"
    for txt_path in sorted(downloaded_dir.glob("*.txt")):
        source = txt_path.stem
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                text = line.strip()
                if not text:
                    continue
                yield Record(text=text, language=lang, provenance="downloaded", source=source)


def iter_manual(lang: str, repo_root: Path) -> Generator[Record, None, None]:
    """
    Purpose: Stream Records from every <lang>/data/raw/manual/*.jsonl file
        (one JSON record per line), excluding rejected.jsonl. Tolerates a
        malformed final line rather than raising, since this is routinely
        run while a scraper is still actively appending to the same file
        (e.g. the processing pipeline started early, alongside ongoing
        collection, rather than waiting for it to finish) -- the writer's
        last line can be only partially flushed to disk at the instant this
        reader reaches it, which is a real, expected race, not corruption.
    Parameters:
        lang: Language name ("hindi" or "nepali").
        repo_root: Repository root path.
    Return: Generator of Record, tagged provenance="manual".
    """
    manual_dir = repo_root / lang / "data" / "raw" / "manual"
    for jsonl_path in sorted(manual_dir.glob("*.jsonl")):
        if jsonl_path.name == "rejected.jsonl":
            continue
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = d.get("text", "")
                if not text:
                    continue
                yield Record(
                    text=text,
                    language=lang,
                    provenance="manual",
                    source=d.get("publisher") or jsonl_path.stem,
                    word_count=d.get("word_count", 0),
                    url=d.get("url"),
                    published_at=d.get("published_at"),
                )


def iter_all_sources(lang: str, repo_root: Path) -> Generator[Record, None, None]:
    """
    Purpose: Stream Records from every raw source (downloaded and manual) for one language.
    Parameters:
        lang: Language name ("hindi" or "nepali").
        repo_root: Repository root path.
    Return: Generator of Record, downloaded sources first, then manual.
    """
    yield from iter_downloaded(lang, repo_root)
    yield from iter_manual(lang, repo_root)
