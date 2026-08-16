"""
normalization.py (scripts.processing.cleaning)

Purpose: The first stage of quality_filters.clean_record -- Unicode/HTML/
digit normalization, before any script-filtering or heuristic checks run.
Split out from the combined quality_filters.py since it's a genuinely
separable concern (turning raw text into a normalized string) from what
comes after (deciding whether that string is Devanagari prose worth
keeping).

Ordering is load-bearing, not incidental -- normalize_unicode_and_digits()
exists specifically to keep NFC normalization, HTML-entity decoding, and
digit canonicalization in the one order that's actually correct, rather than
leaving call sites to get it wrong: html.unescape() must run before the
digit-translate step, since a numeric entity like "&#2361;" is a literal
ASCII-digit sequence until it's decoded -- translating digits first would
mangle the entity's digits before html.unescape() ever sees them (confirmed
by a real regression: an earlier version did this in the wrong order and
broke entity decoding for every numeric entity).

Usage:
    from scripts.processing.cleaning.normalization import normalize_unicode_and_digits
"""

from __future__ import annotations

import html
import unicodedata

# Numbers are never dropped by the character allow-list in devanagari_filter.py
# -- every Western digit (U+0030-0039) is canonicalized to its Devanagari
# equivalent (U+0966-096F) here, before any filtering. This keeps
# digit-heavy content (dates, statistics, financial tables) correctly
# counted as Devanagari-script text by the ratio check downstream, rather
# than penalized as foreign-script noise, and gives the corpus one
# consistent numeral form instead of a mix of Western and Devanagari digits.
ASCII_TO_DEVANAGARI_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")


def normalize_unicode_and_digits(text: str) -> str:
    """
    Purpose: Apply, in the one order that's correct, the three
        normalization steps that must happen before any other cleaning:
        (1) Unicode NFC normalization, (2) HTML-entity decoding (must
        precede step 3 -- see module docstring), (3) canonicalizing every
        Western digit to its Devanagari equivalent.
    Parameters:
        text: Raw input text.
    Return: Normalized text.
    """
    text = unicodedata.normalize("NFC", text)
    text = html.unescape(text)
    text = text.translate(ASCII_TO_DEVANAGARI_DIGITS)
    return text
