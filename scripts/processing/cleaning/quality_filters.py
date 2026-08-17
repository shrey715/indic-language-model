"""
quality_filters.py (scripts.processing.cleaning)

Purpose: Cleaning and validation stage of the Phase 1 corpus pipeline.
Orchestrates the focused modules in this package into one clean_record()
call, applied uniformly to every source -- downloaded (Sangraha) and manual
(Wikipedia + news scrapes) alike -- before dedup and splitting:

  1. normalization.normalize_unicode_and_digits -- NFC normalize, decode
     HTML entities, canonicalize digits (in that specific order; see that
     module's docstring for why).
  2. devanagari_filter.strip_to_devanagari -- strip URLs/HTML, allow-list
     down to Devanagari script + digits + common punctuation, clean up
     whitespace.
  3. privacy_redaction.redact_phone_numbers -- a privacy pass, not a
     quality/language check: redacts phone-number-shaped Devanagari digit
     runs. Must run here specifically -- after digit canonicalization (step
     1) so Western-formatted numbers are already Devanagari, and before the
     word-count-dependent checks below, since redaction changes word count.
     See that module's docstring for exactly what is/isn't covered (email
     addresses need no separate handling -- already destroyed by step 2;
     physical addresses are out of scope entirely).
  4. Gopher-style heuristics (repeated-token spam, digit-heavy boilerplate,
     degenerate mean word length) plus a minimum word count -- defined here
     since they're specific to clean_record's own acceptance policy, not
     reusable primitives like the modules above.
  5. devanagari_filter.devanagari_ratio -- a post-clean re-check, since step
     2 can hollow out a document that was mostly non-Devanagari to begin with.
  6. prose_structure.is_list_like -- rejects documents shaped like a table
     or list rather than sentences, e.g. EasyOCR reading a government
     candidate-list PDF as a run of names, genders, and district labels.
  7. language_id.is_wrong_language -- the one check in this pipeline that
     actually identifies *which* language a document is written in, not
     just whether it looks like Devanagari-script prose; run last (after
     every cheaper structural check has had a chance to reject first) since
     it's the one stage backed by a loaded model rather than a regex/count.

A perplexity filter (scripts/processing/perplexity/) runs as a separate,
later stage in scripts/processing/pipeline/clean_and_split.py rather than
here, since it needs a fitted language model (built once per pipeline run
from a sample of already-cleaned text) rather than being a stateless
per-document check like everything above -- language_id's fastText model,
by contrast, is pretrained and needs no per-corpus fitting, so it belongs
here alongside the other stateless checks.

Language-ID history: fastText LID (the original plan in
docs/directive_phase1.md) was initially left out -- it needed a new
dependency and a model download, and bulk downloads from this network were
heavily throttled for a time (see report/phase1/data_pipeline.tex,
Challenges). No longer true on gnode050 (the model downloads in ~1 second),
so it's now wired in as step 6 above; see language_id.py's module docstring
for the model, the NumPy 2.x wrapper bug it works around, and how its
rejection-confidence threshold was calibrated.

Usage:
    uv run scripts/processing/cleaning/quality_filters.py --lang nepali --dry-run
    uv run scripts/processing/cleaning/quality_filters.py --lang nepali --dry-run --limit 5000
    python -c "from scripts.processing.cleaning.quality_filters import clean_record"
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import argparse
from collections import Counter
from typing import Optional, Tuple

from scripts.common.paths import get_repo_root
from scripts.processing.common.records import Record, iter_all_sources
from scripts.processing.cleaning.normalization import normalize_unicode_and_digits
from scripts.processing.cleaning.devanagari_filter import (
    MAX_DIGIT_CHAR_RATIO,
    MIN_DEVANAGARI_RATIO,
    devanagari_ratio,
    digit_ratio,
    strip_to_devanagari,
)
from scripts.processing.cleaning.privacy_redaction import redact_phone_numbers
from scripts.processing.cleaning.prose_structure import is_list_like
from scripts.processing.cleaning.language_id import DEFAULT_REJECT_CONFIDENCE, is_wrong_language

MIN_WORD_COUNT = 20
MAX_TOP_WORD_SHARE = 0.30  # a single word making up more than this share of all tokens => spam
MIN_MEAN_WORD_LEN = 1.2
MAX_MEAN_WORD_LEN = 15.0


def clean_record(
    record: Record,
    min_words: int = MIN_WORD_COUNT,
    min_devanagari_ratio: float = MIN_DEVANAGARI_RATIO,
    min_language_confidence: float = DEFAULT_REJECT_CONFIDENCE,
) -> Tuple[Optional[Record], Optional[str]]:
    """
    Purpose: Normalize, clean, and validate one raw Record -- see module
        docstring for the full stage list.
    Parameters:
        record: Raw Record to clean.
        min_words: Minimum accepted word count after cleaning.
        min_devanagari_ratio: Minimum accepted Devanagari character ratio after cleaning.
        min_language_confidence: Minimum fastText top-prediction confidence
            required to reject a document as wrong-language (see
            language_id.py's docstring for calibration).
    Return: (cleaned_record, None) if accepted, or (None, rejection_reason) if not.
    """
    text = record.text
    if not text:
        return None, "empty_text"

    text = normalize_unicode_and_digits(text)
    text = strip_to_devanagari(text)

    if not text:
        return None, "empty_after_clean"

    text = redact_phone_numbers(text)

    words = text.split()
    word_count = len(words)
    if word_count < min_words:
        return None, "word_count_below_threshold"

    if not any(not c.isspace() for c in text):
        return None, "empty_after_clean"

    if devanagari_ratio(text) < min_devanagari_ratio:
        return None, "low_devanagari_ratio"

    if digit_ratio(text) > MAX_DIGIT_CHAR_RATIO:
        return None, "digit_heavy_boilerplate"

    if is_list_like(text):
        return None, "list_like_not_prose"

    top_word, top_count = Counter(words).most_common(1)[0]
    if top_count / word_count > MAX_TOP_WORD_SHARE:
        return None, "repeated_token_spam"

    mean_word_len = sum(len(w) for w in words) / word_count
    if not (MIN_MEAN_WORD_LEN <= mean_word_len <= MAX_MEAN_WORD_LEN):
        return None, "degenerate_word_length"

    is_wrong, _predicted_lang, _confidence = is_wrong_language(text, record.language, min_confidence=min_language_confidence)
    if is_wrong:
        return None, "wrong_language"

    cleaned = Record(
        text=text,
        language=record.language,
        provenance=record.provenance,
        source=record.source,
        word_count=word_count,
        url=record.url,
        published_at=record.published_at,
    )
    return cleaned, None


def main() -> None:
    """
    Purpose: CLI entry point -- reports the clean_record() filter funnel
        (seen/accepted counts and rejection reasons, by provenance) for one
        language's raw corpus, without writing any output.
    Parameters: None (arguments are read from sys.argv via argparse).
    Return: None.
    """
    parser = argparse.ArgumentParser(
        description="Report quality-filter funnel stats for a language's raw corpus (no writes)."
    )
    parser.add_argument("--lang", required=True, choices=["hindi", "nepali"])
    parser.add_argument("--limit", type=int, default=None, help="Cap records scanned (for a quick check)")
    parser.add_argument("--dry-run", action="store_true", help="No-op flag kept for symmetry with other scripts; this script never writes files.")
    args = parser.parse_args()

    repo_root = get_repo_root()
    seen = Counter()
    words_seen = Counter()
    accepted = Counter()
    words_accepted = Counter()
    rejections = Counter()

    for i, record in enumerate(iter_all_sources(args.lang, repo_root)):
        if args.limit and i >= args.limit:
            break
        seen[record.provenance] += 1
        words_seen[record.provenance] += record.word_count
        cleaned, reason = clean_record(record)
        if cleaned is None:
            rejections[reason] += 1
            continue
        accepted[record.provenance] += 1
        words_accepted[record.provenance] += cleaned.word_count

    print(f"\n[{args.lang.upper()}] quality_filters funnel (scanned {sum(seen.values()):,} records)")
    for prov in ("downloaded", "manual"):
        if seen[prov] == 0:
            continue
        print(
            f"  {prov:>10}: {seen[prov]:>10,} seen ({words_seen[prov]:,} words) -> "
            f"{accepted[prov]:>10,} accepted ({words_accepted[prov]:,} words)"
        )
    print("  rejection reasons:")
    for reason, count in rejections.most_common():
        print(f"    {reason:<28} {count:>10,}")


if __name__ == "__main__":
    main()
