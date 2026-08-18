"""
devanagari_filter.py (scripts.processing.cleaning)

Purpose: Character-level script filtering -- strip URLs/HTML/non-Devanagari
characters down to Devanagari-script prose, and score the resulting text's
Devanagari/digit character ratios. Split out from the combined
quality_filters.py as the character-level concern, distinct from
normalization.py (Unicode/digit/entity normalization, which must run first)
and prose_structure.py (document-shape heuristics, which run on the
already-stripped text this module produces).

Usage:
    from scripts.processing.cleaning.devanagari_filter import strip_to_devanagari, devanagari_ratio, digit_ratio
"""

from __future__ import annotations

import re

MIN_DEVANAGARI_RATIO = 0.70
MAX_DIGIT_CHAR_RATIO = 0.30  # digit-character share above this => table/ID/phone-number boilerplate

# Unicode ranges for the character allow-list below, kept as named constants
# so it's clear why e.g. ZWNJ survives but Latin letters don't, without
# checking hex ranges against the Unicode block chart. This is an
# allow-list, not a deny-list: Sangraha's web-scraped text mixes in Latin
# brand names, loanwords, and glosses (e.g. "एनसेल (Ncell)"), and
# allow-listing the one script the corpus should contain removes all of that
# in one pass rather than denying script by script.
#   DEVANAGARI_BLOCK    U+0900-U+097F: letters, matras, virama, danda, and
#                       the Devanagari digits ०-९.
#   ZERO_WIDTH_JOINERS  ZWNJ/ZWJ, required to render some conjuncts
#                       correctly (e.g. "क्‍ष").
#   ASCII_DIGITS        Kept only as a defensive fallback -- Western digits
#                       are already canonicalized to Devanagari by
#                       normalization.py before this stage runs.
DEVANAGARI_BLOCK = "ऀ-ॿ"
ZERO_WIDTH_JOINERS = "‌‍"
ASCII_DIGITS = "0-9"
ALLOWED_PUNCTUATION = r".,!?:;\-()\"'–—/"

DEVANAGARI_REGEX = re.compile(f"[{DEVANAGARI_BLOCK}]")
URL_REGEX = re.compile(r"https?://\S+|www\.\S+")
HTML_TAG_REGEX = re.compile(r"<[^>]+>")
ALLOWED_CHARS_REGEX = re.compile(
    f"[^{DEVANAGARI_BLOCK}{ZERO_WIDTH_JOINERS}{ASCII_DIGITS}\\s{ALLOWED_PUNCTUATION}]"
)
DIGIT_REGEX = re.compile(r"[0-9०-९]")
MULTI_SPACE_REGEX = re.compile(r"[ \t]+")
MULTI_BLANK_LINE_REGEX = re.compile(r"\n{3,}")
EMPTY_BRACKETS_REGEX = re.compile(r"\(\s*\)|\"\s*\"|'\s*'")


def strip_to_devanagari(text: str) -> str:
    """
    Purpose: Strip URLs and HTML tags, allow-list characters down to
        Devanagari script + digits + common punctuation + whitespace
        (replacing disallowed characters with a space, not deleting
        outright, so stripping an em-dash or bullet doesn't glue two words
        together -- this also removes literal escape-sequence and
        control-character artifacts, e.g. a literal backslash-n or a stray
        control byte, as a side effect, without needing a dedicated rule for
        each one), clean up brackets left empty by the strip, and normalize
        whitespace/blank lines.
    Parameters:
        text: Text already normalized by normalization.normalize_unicode_and_digits.
    Return: Devanagari-only text with normalized whitespace.
    """
    text = URL_REGEX.sub(" ", text)
    text = HTML_TAG_REGEX.sub(" ", text)
    text = ALLOWED_CHARS_REGEX.sub(" ", text)
    text = EMPTY_BRACKETS_REGEX.sub(" ", text)

    lines = [MULTI_SPACE_REGEX.sub(" ", line).strip() for line in text.splitlines()]
    return MULTI_BLANK_LINE_REGEX.sub("\n\n", "\n".join(l for l in lines if l)).strip()


def devanagari_ratio(text: str) -> float:
    """
    Purpose: Score the fraction of non-whitespace characters that are
        Devanagari script -- the post-clean re-check that catches a
        document that was mostly non-Devanagari to begin with, since
        strip_to_devanagari() can hollow one out to near-nothing.
    Parameters:
        text: Text to score (typically already run through strip_to_devanagari).
    Return: Devanagari character ratio in [0, 1]; 0.0 for text with no non-whitespace characters.
    """
    non_spaces = [c for c in text if not c.isspace()]
    if not non_spaces:
        return 0.0
    return len(DEVANAGARI_REGEX.findall(text)) / len(non_spaces)


def digit_ratio(text: str) -> float:
    """
    Purpose: Score the fraction of non-whitespace characters that are
        digits (either script) -- catches table/ID/phone-number boilerplate
        that's technically Devanagari-heavy but not real prose.
    Parameters:
        text: Text to score.
    Return: Digit character ratio in [0, 1]; 0.0 for text with no non-whitespace characters.
    """
    non_spaces = [c for c in text if not c.isspace()]
    if not non_spaces:
        return 0.0
    return len(DIGIT_REGEX.findall(text)) / len(non_spaces)
