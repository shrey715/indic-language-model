"""
collect.py (scripts.collection.archive_org)

Purpose: CLI entry point for the Internet Archive Digital Library of India
collector -- discovers genuine-DLI item identifiers (search.py), downloads
each item's OCR text file, applies the same lightweight word-count/
Devanagari-ratio filter every other manual source uses, and writes to the
manual-corpus JSONL shape (<lang>/data/raw/manual/archive_org_dli_<lang>.jsonl).

Compliance: archive.org's robots.txt is fully open (`User-agent: *` /
`Disallow: /control/` / `Disallow: /report/` only -- confirmed live,
2026-08-16), so this doesn't need per-run RobotsChecker gating the way
government/news sources do; a fixed one-time confirmation plus a polite
crawl delay is sufficient. Still identifies with the project's standard
research User-Agent and rate-limits requests (metadata + text fetch = 2
requests per item; a full 45k-item Hindi scan is a lot of requests, so the
delay matters for being a good citizen, not just formally allowed).

Text source: each DLI item's "<basename>_djvu.txt" file is the OCR output
from the original scanning project -- picked over the alternative hOCR/XML
files since it's already plain text, no markup stripping needed (see
search.py's module docstring for how "genuine DLI" was verified, and why
the naive language-tag search across all of archive.org would have pulled
in spam).

Usage:
    uv run scripts/collection/archive_org/collect.py --lang hindi --limit 50 --dry-run
    uv run scripts/collection/archive_org/collect.py --lang hindi --limit 500
    uv run scripts/collection/archive_org/collect.py --lang hindi
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import argparse
import concurrent.futures
import itertools
import json
import logging
import re
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import requests

from scripts.common.paths import get_repo_root
from scripts.collection.common.compliance import USER_AGENT
from scripts.collection.common.crawl_state import CrawlState
from scripts.collection.archive_org.search import search_broad_identifiers, search_dli_identifiers

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ArchiveOrgCollector")

REQUEST_TIMEOUT = 30
# archive.org has no published crawl-delay. A single-threaded 2-requests-
# per-item + 0.5s delay measured ~8.5s/item on a real run (dominated by
# request latency, not the delay) -- ~9.5 hours for a 4,000-item batch,
# impractically slow. MAX_WORKERS concurrent connections to a large,
# well-provisioned nonprofit service is a modest, reasonable middle ground
# between that and hammering the server with hundreds of parallel requests.
MAX_WORKERS = 8
METADATA_URL = "https://archive.org/metadata/{identifier}"
DOWNLOAD_URL = "https://archive.org/download/{identifier}/{filename}"

DEVANAGARI_REGEX = re.compile(r"[ऀ-ॿ]")
MIN_DEVANAGARI_RATIO = 0.70
MIN_WORD_COUNT = 50  # higher than the 30-word floor used elsewhere: OCR'd book text is noisy enough that very short accepted fragments are more likely pure noise
MULTI_SPACE_REGEX = re.compile(r"[ \t]+")
MULTI_BLANK_LINE_REGEX = re.compile(r"\n{3,}")
ASCII_TO_DEVANAGARI_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")

# Two collection modes, matching search.py's two search strategies. "dli"
# (default) is the curated Digital Library of India namespace; "broad" is
# the archive-wide, uncurated search -- only appropriate where DLI coverage
# is negligible (see search.py's module docstring). Each mode gets its own
# publisher tag and output/checkpoint files so provenance stays traceable
# and the two never collide on append.
MODES = {
    "dli": {"search_fn": search_dli_identifiers, "publisher": "archive_org_dli"},
    "broad": {"search_fn": search_broad_identifiers, "publisher": "archive_org_broad"},
}


@dataclass
class ArchiveOrgRecord:
    """
    Purpose: One accepted archive.org DLI book, in the manual-corpus record
        shape every other source uses.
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
    document_title: str
    collection_method: str = "archive_org_dli_collector"


def find_djvu_text_filename(metadata: Dict[str, Any]) -> Optional[str]:
    """
    Purpose: Locate the OCR plain-text file in an archive.org item's file
        listing -- named "<something>_djvu.txt" by convention.
    Parameters:
        metadata: Parsed JSON from https://archive.org/metadata/<identifier>.
    Return: The file's name (not full URL), or None if no such file exists.
    """
    for f in metadata.get("files", []):
        name = f.get("name", "")
        if name.endswith("_djvu.txt"):
            return name
    return None


def clean_ocr_text(raw_text: str) -> str:
    """
    Purpose: Light whitespace normalization plus digit canonicalization for
        one book's raw OCR text (full Devanagari-allow-list cleaning happens
        later in scripts/processing/cleaning/quality_filters.py; this only
        tidies whitespace and keeps digits from diluting the Devanagari-ratio
        check below, matching the convention already established in
        scripts/collection/government_pdfs/ocr.py).
    Parameters:
        raw_text: Raw text from a "_djvu.txt" file.
    Return: Whitespace-normalized, digit-canonicalized text.
    """
    text = unicodedata.normalize("NFC", raw_text)
    text = text.translate(ASCII_TO_DEVANAGARI_DIGITS)
    lines = [MULTI_SPACE_REGEX.sub(" ", line).strip() for line in text.splitlines()]
    text = MULTI_BLANK_LINE_REGEX.sub("\n\n", "\n".join(l for l in lines if l))
    return text.strip()


def collect_item(identifier: str, lang: str, publisher: str, session: requests.Session) -> Optional[ArchiveOrgRecord]:
    """
    Purpose: Fetch one archive.org item's metadata and OCR text, apply the
        lightweight word-count/Devanagari-ratio filter, and build a record
        if accepted. This filter is the only thing standing between a
        "broad" mode search and spam/junk content (see search.py's module
        docstring) -- it isn't optional the way it might look for "dli"
        mode, where the namespace itself already does most of the work.
    Parameters:
        identifier: archive.org item identifier (e.g. "in.ernet.dli.2015.345842").
        lang: Language name ("hindi" or "nepali").
        publisher: Publisher tag to stamp on the record (MODES[mode]["publisher"]).
        session: Shared requests.Session.
    Return: ArchiveOrgRecord on success, or None if rejected/unfetchable.
    """
    try:
        meta_resp = session.get(METADATA_URL.format(identifier=identifier), timeout=REQUEST_TIMEOUT)
        meta_resp.raise_for_status()
        metadata = meta_resp.json()
    except (requests.RequestException, ValueError) as e:
        logger.warning(f"  {identifier}: metadata fetch failed ({e})")
        return None

    txt_filename = find_djvu_text_filename(metadata)
    if txt_filename is None:
        return None

    try:
        text_resp = session.get(DOWNLOAD_URL.format(identifier=identifier, filename=txt_filename), timeout=REQUEST_TIMEOUT)
        text_resp.raise_for_status()
    except requests.RequestException as e:
        logger.warning(f"  {identifier}: text download failed ({e})")
        return None

    text = clean_ocr_text(text_resp.text)
    if not text:
        return None

    word_count = len(text.split())
    if word_count < MIN_WORD_COUNT:
        return None

    non_spaces = [c for c in text if not c.isspace()]
    dev_ratio = len(DEVANAGARI_REGEX.findall(text)) / max(len(non_spaces), 1)
    if dev_ratio < MIN_DEVANAGARI_RATIO:
        return None

    title = metadata.get("metadata", {}).get("title") or identifier
    published_at = metadata.get("metadata", {}).get("date") or ""

    return ArchiveOrgRecord(
        text=text,
        url=f"https://archive.org/details/{identifier}",
        publisher=publisher,
        published_at=published_at,
        fetched_at=datetime.now(timezone.utc).isoformat(),
        language=lang,
        word_count=word_count,
        document_title=title,
    )


def run(lang: str, repo_root: Path, mode: str, limit: Optional[int], dry_run: bool) -> None:
    """
    Purpose: Discover, fetch, filter, and write archive.org books for one
        language, resumable via CrawlState so a long scan can be stopped
        and restarted without re-fetching already-seen items.
    Parameters:
        lang: Language name ("hindi" or "nepali").
        repo_root: Repository root path.
        mode: One of MODES's keys ("dli" or "broad") -- see MODES and search.py's module docstring.
        limit: Optional cap on items accepted (discovery/fetch is not
            capped by this beyond the underlying search, so already-visited
            items are still skipped cheaply).
        dry_run: If True, discover and report a few candidates without fetching/writing.
    Return: None.
    """
    search_fn = MODES[mode]["search_fn"]
    publisher = MODES[mode]["publisher"]

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    out_dir = repo_root / lang / "data" / "raw" / "manual"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{publisher}_{lang}.jsonl"
    state = CrawlState(out_dir / f".crawl_state_{publisher}.json")

    if dry_run:
        logger.info(f"[{lang.upper()}] Dry run ({mode} mode): listing first 10 candidate identifiers...")
        for i, identifier in enumerate(search_fn(lang, session, max_results=10)):
            logger.info(f"  candidate: {identifier}")
        return

    def unvisited_identifiers():
        """
        Purpose: Filter the discovery stream down to identifiers not
            already checkpointed, so resumed runs skip prior work cheaply
            (a set lookup) before ever issuing a request for them.
        Parameters: None (closes over lang, session, state, search_fn).
        Return: Generator of identifier strings.
        """
        for identifier in search_fn(lang, session):
            if not state.has_visited(identifier):
                yield identifier

    id_iter = unvisited_identifiers()
    accepted = 0
    seen = 0
    total_words = 0

    with open(out_path, "a", encoding="utf-8") as out_f, concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        while not (limit and accepted >= limit):
            batch = list(itertools.islice(id_iter, MAX_WORKERS))
            if not batch:
                break
            for identifier in batch:
                state.mark_visited(identifier)

            futures = {executor.submit(collect_item, identifier, lang, publisher, session): identifier for identifier in batch}
            for future in concurrent.futures.as_completed(futures):
                identifier = futures[future]
                seen += 1
                try:
                    record = future.result()
                except Exception as e:
                    logger.warning(f"  {identifier}: unexpected error ({e})")
                    continue
                if record is not None:
                    out_f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
                    accepted += 1
                    total_words += record.word_count
                    logger.info(f"[{lang.upper()}] Accepted {accepted}: {identifier} ({record.word_count:,} words) -- {record.document_title[:60]}")

            # Flush the output file and save the checkpoint together after
            # every batch (not just periodically) -- a 6-hour SLURM wall-
            # clock limit means this process can be killed at any moment
            # with no warning, and a batch is only MAX_WORKERS items, so
            # this is cheap insurance: at most MAX_WORKERS books need
            # re-fetching on resume, not however many accumulated since the
            # last periodic checkpoint. An earlier version saved state only
            # every 200 *seen* items -- confirmed on a real run that this
            # left 118 already-downloaded books completely uncheckpointed
            # (zero saves had fired yet), which would have silently
            # re-fetched all of them from scratch had the session been
            # killed at that point.
            out_f.flush()
            state.save()
            if seen % 200 < MAX_WORKERS:
                logger.info(f"  ... {seen:,} items checked, {accepted:,} accepted ({total_words:,} words so far)")

        if limit and accepted >= limit:
            logger.info(f"[{lang.upper()}] Reached --limit ({limit}); stopping.")
    logger.info(f"[{lang.upper()}] Finished: {accepted:,} book(s) accepted ({total_words:,} words) out of {seen:,} newly-checked item(s).")


def main() -> None:
    """
    Purpose: CLI entry point -- parses arguments and runs the archive.org
        DLI collector for one language.
    Parameters: None (arguments are read from sys.argv via argparse).
    Return: None.
    """
    parser = argparse.ArgumentParser(description="Collect Devanagari-script books from Internet Archive.")
    parser.add_argument("--lang", required=True, choices=["hindi", "nepali"])
    parser.add_argument("--mode", default="dli", choices=list(MODES.keys()), help="'dli' (default): curated Digital Library of India namespace. 'broad': archive-wide search -- only appropriate where DLI coverage is negligible (see search.py); always applies full post-fetch quality filtering.")
    parser.add_argument("--limit", type=int, default=None, help="Cap books accepted (useful for testing; a full Hindi DLI scan covers ~45,700 candidate items)")
    parser.add_argument("--dry-run", action="store_true", help="List a few candidate identifiers without fetching/writing")
    args = parser.parse_args()

    run(
        lang=args.lang,
        repo_root=get_repo_root(),
        mode=args.mode,
        limit=args.limit,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
