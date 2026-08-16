"""
extract_text.py (scripts.collection.government_pdfs)

Purpose: Extract embedded text from PDFs downloaded by collect.py and write
accepted pages into the same manual-corpus JSONL shape used elsewhere in the
pipeline (<lang>/data/raw/manual/government_pdf_<publisher>.jsonl), so
scripts/processing/common/records.py's existing manual-source loader picks
them up with no changes -- the same pattern scripts/collection/wikipedia/
extract.py already uses (its own lightweight Devanagari-ratio/word-count
filter at write time, with the full quality_filters.clean_record gate
reapplied later by the processing pipeline). This script deliberately
duplicates that lightweight filter rather than importing from
scripts/processing/, since scripts/collection/ and scripts/processing/ are
kept independent -- everything in scripts/processing/ shares sibling imports
and had to move together, but neither collection script needs anything from
it.

Embedded-text only, no OCR: for each PDF, a handful of pages are sampled via
pdfplumber's extract_text(); if the sampled pages yield too little text per
page on average, the whole document is treated as scanned/no-text-layer and
skipped entirely (see is_likely_scanned / MIN_AVG_CHARS_PER_SAMPLED_PAGE).
This is a deliberate scope decision, not an oversight -- scanned/legacy-font
PDFs are handled separately by ocr.py, which OCRs the rendered page image
instead of trusting the PDF's embedded character codes.

Per-page granularity: one output record per accepted page, not per document.
A single bad page (a data table, a scanned annex) in an otherwise good
200-page report shouldn't sink the whole document -- each page is checked
independently against the same word-count/Devanagari-ratio thresholds
scripts/collection/wikipedia/extract.py uses.

Usage:
    uv run scripts/collection/government_pdfs/extract_text.py --lang nepali --dry-run
    uv run scripts/collection/government_pdfs/extract_text.py --lang nepali --publisher nrb_nepal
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
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pdfplumber

from scripts.common.paths import get_repo_root
from scripts.collection.government_pdfs.publishers import load_download_manifest, manifest_key

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("GovPDFExtractor")

DEVANAGARI_REGEX = re.compile(r"[ऀ-ॿ]")
MIN_DEVANAGARI_RATIO = 0.70
MIN_WORD_COUNT = 30

SAMPLE_PAGES_FOR_SCAN_CHECK = 5
MIN_AVG_CHARS_PER_SAMPLED_PAGE = 200
MULTI_SPACE_REGEX = re.compile(r"[ \t]+")
MULTI_BLANK_LINE_REGEX = re.compile(r"\n{3,}")


@dataclass
class PDFPageRecord:
    """
    Purpose: One accepted PDF page, in the manual-corpus record shape
        (mirrors WikiRecord in scripts/collection/wikipedia/extract.py) plus
        PDF-specific provenance fields.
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
    page_number: int
    source_type: str = "government_annual_report"
    text_extraction_method: str = "embedded_pdf_text"
    ocr_used: bool = False
    collection_method: str = "government_pdf_extractor"


def parse_pdf_date(raw: Optional[str]) -> Optional[str]:
    """
    Purpose: Parse a PDF metadata date string (format "D:YYYYMMDDHHmmSS...")
        into an ISO-8601 date.
    Parameters:
        raw: Raw PDF metadata date string, or None.
    Return: "YYYY-MM-DD" string, or None if unparseable.
    """
    if not raw:
        return None
    match = re.search(r"D:(\d{4})(\d{2})(\d{2})", raw)
    if not match:
        return None
    year, month, day = match.groups()
    try:
        return datetime(int(year), int(month), int(day), tzinfo=timezone.utc).date().isoformat()
    except ValueError:
        return None


def is_likely_scanned(pdf: "pdfplumber.PDF", sample_size: int = SAMPLE_PAGES_FOR_SCAN_CHECK) -> bool:
    """
    Purpose: Cheaply decide whether a PDF has a real text layer by sampling
        its first few pages, rather than extracting every page before
        finding out the whole document is a scan.
    Parameters:
        pdf: Open pdfplumber.PDF.
        sample_size: Number of leading pages to sample.
    Return: True if the document looks scanned/text-layer-free (should be skipped entirely).
    """
    pages_to_sample = pdf.pages[:sample_size]
    if not pages_to_sample:
        return True
    total_chars = sum(len((page.extract_text() or "").strip()) for page in pages_to_sample)
    avg_chars = total_chars / len(pages_to_sample)
    return avg_chars < MIN_AVG_CHARS_PER_SAMPLED_PAGE


def clean_page_text(raw_text: str) -> str:
    """
    Purpose: Light whitespace normalization for one page's extracted text
        (full Devanagari-allow-list cleaning happens later in
        scripts/processing/cleaning/quality_filters.py; this only tidies
        pdfplumber's line-wrapping artifacts).
    Parameters:
        raw_text: Raw text returned by pdfplumber's page.extract_text().
    Return: Whitespace-normalized text.
    """
    lines = [MULTI_SPACE_REGEX.sub(" ", line).strip() for line in raw_text.splitlines()]
    text = MULTI_BLANK_LINE_REGEX.sub("\n\n", "\n".join(l for l in lines if l))
    return text.strip()


def extract_pdf_pages(
    pdf_path: Path, manifest_entry: Dict[str, Any], language: str
) -> Tuple[List[PDFPageRecord], Optional[str]]:
    """
    Purpose: Extract and lightly filter every page of one PDF. Distinguishes
        two distinct zero-page failure modes rather than lumping them
        together: a genuinely scanned/image-only document (caught early by
        is_likely_scanned) versus a document with a real text layer that
        decodes to non-Devanagari garbage -- the latter happens with older
        Nepali government PDFs authored in legacy non-Unicode fonts
        (Preeti/Kantipur-style), where every character code renders as
        Latin-looking gibberish instead of the Devanagari glyph it was
        actually meant to represent. Both cases correctly yield zero
        records either way (the Devanagari-ratio filter rejects legacy-font
        pages on its own), but only the second is worth flagging separately
        for future encoding-detection work.
    Parameters:
        pdf_path: Path to the local PDF file.
        manifest_entry: This PDF's entry from download_manifest.jsonl (url, publisher, fetched_at, ...).
        language: Language name ("hindi" or "nepali").
    Return: (accepted_records, skip_reason). skip_reason is None on success
        (records non-empty), else one of "scanned_no_text_layer",
        "likely_legacy_font_encoding", "no_valid_pages", or "extraction_error:<message>".
    """
    records: List[PDFPageRecord] = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            if is_likely_scanned(pdf):
                return records, "scanned_no_text_layer"

            document_title = (pdf.metadata or {}).get("Title") or pdf_path.stem
            published_at = parse_pdf_date((pdf.metadata or {}).get("CreationDate")) or manifest_entry.get("fetched_at", "")

            pages_with_enough_words = 0
            pages_low_devanagari = 0

            for page_number, page in enumerate(pdf.pages, start=1):
                raw_text = page.extract_text() or ""
                text = clean_page_text(raw_text)
                if not text:
                    continue

                words = text.split()
                word_count = len(words)
                if word_count < MIN_WORD_COUNT:
                    continue
                pages_with_enough_words += 1

                non_spaces = [c for c in text if not c.isspace()]
                dev_ratio = len(DEVANAGARI_REGEX.findall(text)) / max(len(non_spaces), 1)
                if dev_ratio < MIN_DEVANAGARI_RATIO:
                    pages_low_devanagari += 1
                    continue

                records.append(
                    PDFPageRecord(
                        text=text,
                        url=manifest_entry.get("url", ""),
                        publisher=manifest_entry.get("publisher", "unknown"),
                        published_at=published_at,
                        fetched_at=manifest_entry.get("fetched_at", datetime.now(timezone.utc).isoformat()),
                        language=language,
                        word_count=word_count,
                        document_title=document_title,
                        page_number=page_number,
                    )
                )
    except Exception as e:
        return records, f"extraction_error:{e}"

    if records:
        return records, None
    if pages_with_enough_words > 0 and pages_low_devanagari == pages_with_enough_words:
        return records, "likely_legacy_font_encoding"
    return records, "no_valid_pages"


def run(lang: str, repo_root: Path, publisher: Optional[str], limit: Optional[int], dry_run: bool) -> None:
    """
    Purpose: Extract every downloaded PDF for one language (optionally
        filtered to one publisher), writing accepted pages to
        <lang>/data/raw/manual/government_pdf_<publisher>.jsonl per publisher.
    Parameters:
        lang: Language name ("hindi" or "nepali").
        repo_root: Repository root path.
        publisher: Optional publisher name to restrict extraction to.
        limit: Optional cap on PDFs processed (for testing).
        dry_run: If True, extract and report but write no output files.
    Return: None.
    """
    gov_pdf_dir = repo_root / lang / "data" / "raw" / "manual" / "government_pdf"
    manifest = load_download_manifest(gov_pdf_dir)
    if not manifest:
        logger.warning(f"No download_manifest.jsonl found under {gov_pdf_dir} -- run collect.py first.")
        return

    pdf_paths = sorted(gov_pdf_dir.glob("*/*.pdf"))
    if publisher:
        pdf_paths = [p for p in pdf_paths if p.parent.name == publisher]
    if limit:
        pdf_paths = pdf_paths[:limit]

    logger.info(f"[{lang.upper()}] Extracting {len(pdf_paths)} PDF(s)...")

    out_files: Dict[str, Any] = {}
    pages_written = 0
    words_written = 0
    skip_reasons: Dict[str, int] = {}

    for pdf_path in pdf_paths:
        entry = manifest.get(manifest_key(pdf_path.parent.name, pdf_path))
        if entry is None:
            logger.warning(f"  {pdf_path.name}: not in download_manifest.jsonl, skipping")
            continue

        pub = entry.get("publisher", "unknown")
        page_records, skip_reason = extract_pdf_pages(pdf_path, entry, lang)
        if skip_reason is not None:
            skip_reasons[skip_reason] = skip_reasons.get(skip_reason, 0) + 1
            logger.info(f"  {pdf_path.name}: 0 pages accepted ({skip_reason})")
            continue

        logger.info(f"  {pdf_path.name}: {len(page_records)} page(s) accepted")

        if not dry_run:
            if pub not in out_files:
                out_dir = repo_root / lang / "data" / "raw" / "manual"
                out_files[pub] = open(out_dir / f"government_pdf_{pub}.jsonl", "a", encoding="utf-8")
            for rec in page_records:
                out_files[pub].write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

        pages_written += len(page_records)
        words_written += sum(r.word_count for r in page_records)

    for f in out_files.values():
        f.close()

    logger.info(f"[{lang.upper()}] Finished: {pages_written:,} pages accepted ({words_written:,} words)")
    for reason, count in skip_reasons.items():
        logger.info(f"  {count} document(s) skipped: {reason}")


def main() -> None:
    """
    Purpose: CLI entry point -- parses arguments and extracts downloaded
        government PDFs for one language.
    Parameters: None (arguments are read from sys.argv via argparse).
    Return: None.
    """
    parser = argparse.ArgumentParser(description="Extract embedded text from downloaded government PDFs (no OCR).")
    parser.add_argument("--lang", required=True, choices=["hindi", "nepali"])
    parser.add_argument("--publisher", default=None, help="Restrict extraction to one publisher (matches the download subdirectory name)")
    parser.add_argument("--limit", type=int, default=None, help="Cap number of PDFs processed (useful for testing)")
    parser.add_argument("--dry-run", action="store_true", help="Extract and report without writing output files")
    args = parser.parse_args()

    run(
        lang=args.lang,
        repo_root=get_repo_root(),
        publisher=args.publisher,
        limit=args.limit,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
