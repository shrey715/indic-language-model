"""
ocr.py (scripts.collection.government_pdfs)

Purpose: OCR downloaded government PDFs that extract_text.py cannot recover
text from -- scanned image-only documents (NSO Nepal) and documents
authored in legacy non-Unicode Devanagari fonts (Preeti/Kantipur-style, NRB
Nepal), both confirmed dead ends for embedded-text extraction (see
extract_text.py's module docstring). Both cases are solvable by OCR because
OCR reads rendered pixels, not the PDF's underlying character codes: a
legacy-font PDF still *displays* correct-looking Devanagari glyphs (that's
the whole point of those fonts), so rasterizing the page to an image and
running a Devanagari-script OCR model against it sidesteps the encoding
problem entirely, the same way a scanned photograph of the same page would.

Every page of every selected PDF is rendered at 300 DPI via pdfplumber
(pypdfium2-backed, no system poppler/imagemagick dependency) and OCR'd with
EasyOCR's Devanagari-script recognizer, running on GPU (this project's
original sandbox had no GPU; this script assumes one is available, per
GNODE_HANDOFF.md). Reuses PDFPageRecord, load_download_manifest,
parse_pdf_date, and clean_page_text from extract_text.py / publishers.py
rather than duplicating them -- collection scripts import from each other
freely; the independence rule is specifically about not depending on
scripts/processing/.

Output goes to a separate <lang>/data/raw/manual/government_pdf_<publisher>_ocr.jsonl
file (not the embedded-extraction file) so OCR and embedded-text output
never collide on append, and so OCR's provenance stays traceable if its
error profile ever needs auditing separately. scripts/processing/common/
records.py's manual loader glob-matches every *.jsonl in the directory
regardless of name, so this needs no changes downstream.

Digit normalization: OCR on Nepali government documents frequently yields a
mix of Devanagari numerals (०-९) and Western numerals (0-9) depending on
what the source document actually used and how the recognizer reads a given
glyph. Left mixed, this both undercounts a page's true Devanagari-script
content (Western '0'-'9' fall outside the U+0900-U+097F block the ratio
filter checks) and leaves inconsistent numeral forms in the training
corpus. Every Western digit is transliterated to its Devanagari equivalent
(str.translate, ASCII_TO_DEVANAGARI_DIGITS) immediately after NFC
normalization and before any filtering -- numbers are never dropped by the
character allow-list, only canonicalized to one script-consistent form.
This mirrors a page's numeric content being real Devanagari-script prose
(dates, statistics, financial tables), which is exactly what these
government-report pages are full of.

Multi-GPU: this script itself has no GPU-selection logic -- run one process
per GPU externally (CUDA_VISIBLE_DEVICES=0/1/2/3), each with a different
--shard-index against the same --shard-count, and run()'s interleaved
pdf_paths[shard_index::shard_count] slicing splits the work between them.
See run()'s docstring for why shards write to separate output files rather
than sharing one.

Usage:
    uv run scripts/collection/government_pdfs/ocr.py --lang nepali --publisher nrb_nepal --dry-run
    uv run scripts/collection/government_pdfs/ocr.py --lang nepali --publisher nrb_nepal
    uv run scripts/collection/government_pdfs/ocr.py --lang nepali --publisher nso_nepal
    CUDA_VISIBLE_DEVICES=0 uv run scripts/collection/government_pdfs/ocr.py --lang nepali --publisher moha_nepal --shard-index 0 --shard-count 4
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
import unicodedata
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pdfplumber

from scripts.common.paths import get_repo_root
from scripts.collection.government_pdfs.publishers import load_download_manifest, manifest_key
from scripts.collection.government_pdfs.extract_text import (
    DEVANAGARI_REGEX,
    MIN_DEVANAGARI_RATIO,
    MIN_WORD_COUNT,
    PDFPageRecord,
    clean_page_text,
    parse_pdf_date,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("GovPDFOCR")

RENDER_DPI = 300
LANG_TO_EASYOCR_CODE = {"nepali": "ne", "hindi": "hi"}

# U+0030-0039 (ASCII '0'-'9') -> U+0966-096F (Devanagari '०'-'९'), in order.
ASCII_TO_DEVANAGARI_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")


def get_ocr_reader(lang: str):
    """
    Purpose: Build one EasyOCR Reader for the given language, GPU-backed.
        Model weights are downloaded to ~/.EasyOCR on first use. Built once
        per run (not per page/document) since loading is the expensive part.
    Parameters:
        lang: Language name ("hindi" or "nepali").
    Return: An easyocr.Reader instance.
    """
    import easyocr

    easyocr_code = LANG_TO_EASYOCR_CODE[lang]
    logger.info(f"Loading EasyOCR reader for '{easyocr_code}' (GPU)...")
    reader = easyocr.Reader([easyocr_code], gpu=True, verbose=False)
    logger.info("EasyOCR reader ready.")
    return reader


def normalize_ocr_text(raw_text: str) -> str:
    """
    Purpose: Canonicalize OCR output before any quality filtering: NFC
        Unicode normalization, then transliterate every Western digit to
        its Devanagari equivalent so numeric content is never treated as
        non-Devanagari noise and never silently dropped.
    Parameters:
        raw_text: Joined OCR text for one page.
    Return: Normalized text.
    """
    text = unicodedata.normalize("NFC", raw_text)
    text = text.translate(ASCII_TO_DEVANAGARI_DIGITS)
    return text


def ocr_pdf_pages(
    pdf_path: Path, manifest_entry: Dict[str, Any], language: str, reader, max_pages: Optional[int]
) -> Tuple[List[PDFPageRecord], Optional[str]]:
    """
    Purpose: Render every page of one PDF to an image and OCR it, applying
        the same lightweight word-count/Devanagari-ratio filter
        extract_text.py uses for embedded text, so OCR and embedded-text
        pages are held to identical quality bars.
    Parameters:
        pdf_path: Path to the local PDF file.
        manifest_entry: This PDF's entry from download_manifest.jsonl.
        language: Language name ("hindi" or "nepali").
        reader: Preloaded easyocr.Reader for this language.
        max_pages: Optional cap on pages OCR'd per document (for testing).
    Return: (accepted_records, skip_reason). skip_reason is None on success
        (records non-empty), else "no_valid_pages" or "extraction_error:<message>".
    """
    records: List[PDFPageRecord] = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            document_title = (pdf.metadata or {}).get("Title") or pdf_path.stem
            published_at = parse_pdf_date((pdf.metadata or {}).get("CreationDate")) or manifest_entry.get("fetched_at", "")

            pages = pdf.pages[:max_pages] if max_pages else pdf.pages
            for page_number, page in enumerate(pages, start=1):
                image = page.to_image(resolution=RENDER_DPI).original
                blocks = reader.readtext(np.array(image), detail=0, paragraph=True)
                raw_text = "\n".join(blocks)
                text = clean_page_text(normalize_ocr_text(raw_text))
                if not text:
                    continue

                words = text.split()
                word_count = len(words)
                if word_count < MIN_WORD_COUNT:
                    continue

                non_spaces = [c for c in text if not c.isspace()]
                dev_ratio = len(DEVANAGARI_REGEX.findall(text)) / max(len(non_spaces), 1)
                if dev_ratio < MIN_DEVANAGARI_RATIO:
                    continue

                records.append(
                    PDFPageRecord(
                        text=text,
                        url=manifest_entry.get("url", ""),
                        publisher=manifest_entry.get("publisher", "unknown"),
                        published_at=published_at,
                        fetched_at=manifest_entry.get("fetched_at", ""),
                        language=language,
                        word_count=word_count,
                        document_title=document_title,
                        page_number=page_number,
                        text_extraction_method="ocr_easyocr",
                        ocr_used=True,
                    )
                )
    except Exception as e:
        return records, f"extraction_error:{e}"

    if records:
        return records, None
    return records, "no_valid_pages"


def run(
    lang: str,
    repo_root: Path,
    publisher: Optional[str],
    limit: Optional[int],
    max_pages: Optional[int],
    dry_run: bool,
    shard_index: int = 0,
    shard_count: int = 1,
) -> None:
    """
    Purpose: OCR every downloaded PDF for one language (optionally filtered
        to one publisher), writing accepted pages to
        <lang>/data/raw/manual/government_pdf_<publisher>_ocr.jsonl.
    Parameters:
        lang: Language name ("hindi" or "nepali").
        repo_root: Repository root path.
        publisher: Optional publisher name to restrict OCR to.
        limit: Optional cap on PDFs processed (for testing).
        max_pages: Optional cap on pages OCR'd per PDF (for testing).
        dry_run: If True, OCR and report but write no output files.
        shard_index: This process's 0-indexed shard number, for splitting
            one publisher's PDFs across several concurrent OCR processes
            (e.g. one per GPU via CUDA_VISIBLE_DEVICES -- this function
            itself has no GPU-selection logic, since that's set externally
            per-process, not something to plumb through here). Combined
            with shard_count via interleaved slicing (pdf_paths[shard_index
            ::shard_count]) so shards stay balanced even if PDF sizes vary.
        shard_count: Total number of concurrent shards; 1 (default) means
            no sharding, same behavior and output filename as before.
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
    if shard_count > 1:
        pdf_paths = pdf_paths[shard_index::shard_count]

    if not pdf_paths:
        logger.warning("No PDFs matched -- nothing to OCR.")
        return

    reader = get_ocr_reader(lang)

    shard_tag = f" (shard {shard_index}/{shard_count})" if shard_count > 1 else ""
    logger.info(f"[{lang.upper()}] OCR'ing {len(pdf_paths)} PDF(s){shard_tag}...")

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
        page_records, skip_reason = ocr_pdf_pages(pdf_path, entry, lang, reader, max_pages)
        if skip_reason is not None:
            skip_reasons[skip_reason] = skip_reasons.get(skip_reason, 0) + 1
            logger.info(f"  {pdf_path.name}: 0 pages accepted ({skip_reason})")
            continue

        logger.info(f"  {pdf_path.name}: {len(page_records)} page(s) accepted")

        if not dry_run:
            if pub not in out_files:
                out_dir = repo_root / lang / "data" / "raw" / "manual"
                # Sharded runs write to separate per-shard files rather than
                # sharing one append target -- concurrent processes writing
                # to the same file via independent "a"-mode handles isn't
                # safe once a single line exceeds PIPE_BUF (a full OCR'd
                # page routinely does), risking interleaved/corrupted
                # lines. records.py's manual loader glob-matches every
                # *.jsonl regardless of name, so these need no merge step.
                shard_suffix = f"_shard{shard_index}" if shard_count > 1 else ""
                out_files[pub] = open(out_dir / f"government_pdf_{pub}_ocr{shard_suffix}.jsonl", "a", encoding="utf-8")
            for rec in page_records:
                out_files[pub].write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

        pages_written += len(page_records)
        words_written += sum(r.word_count for r in page_records)

    for f in out_files.values():
        f.close()

    logger.info(f"[{lang.upper()}] Finished{shard_tag}: {pages_written:,} pages accepted ({words_written:,} words)")
    for reason, count in skip_reasons.items():
        logger.info(f"  {count} document(s) skipped: {reason}")


def main() -> None:
    """
    Purpose: CLI entry point -- parses arguments and OCRs downloaded
        government PDFs for one language.
    Parameters: None (arguments are read from sys.argv via argparse).
    Return: None.
    """
    parser = argparse.ArgumentParser(description="OCR downloaded government PDFs (scanned or legacy-font documents).")
    parser.add_argument("--lang", required=True, choices=["hindi", "nepali"])
    parser.add_argument("--publisher", default=None, help="Restrict OCR to one publisher (matches the download subdirectory name)")
    parser.add_argument("--limit", type=int, default=None, help="Cap number of PDFs processed (useful for testing)")
    parser.add_argument("--max-pages", type=int, default=None, help="Cap pages OCR'd per PDF (useful for testing)")
    parser.add_argument("--dry-run", action="store_true", help="OCR and report without writing output files")
    parser.add_argument("--shard-index", type=int, default=0, help="This process's 0-indexed shard number (run one process per GPU via CUDA_VISIBLE_DEVICES, each with a different --shard-index)")
    parser.add_argument("--shard-count", type=int, default=1, help="Total concurrent shards (default 1 = no sharding)")
    args = parser.parse_args()

    run(
        lang=args.lang,
        repo_root=get_repo_root(),
        publisher=args.publisher,
        limit=args.limit,
        max_pages=args.max_pages,
        dry_run=args.dry_run,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
    )


if __name__ == "__main__":
    main()
