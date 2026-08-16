"""
prose_structure.py (scripts.processing.cleaning)

Purpose: Document-shape heuristic that runs after character-level filtering
(devanagari_filter.py) -- decides whether accepted, script-valid text
actually reads as prose rather than a table or list. Split out from the
combined quality_filters.py since it's a genuinely separable concern
(document structure) from character-level script filtering.

Usage:
    from scripts.processing.cleaning.prose_structure import is_list_like
"""

from __future__ import annotations

import re

# Sentence-final punctuation density (terminators per word) is the signal
# is_list_like uses to separate prose from tables/lists. MIN_SENTENCE_
# TERMINATOR_DENSITY was set from real corpus data, not picked by eye:
# scored across 400+ documents from each of this project's three trusted
# prose sources (Wikipedia, OnlineKhabar, Setopati -- see
# scripts.processing.perplexity.filter.TRUSTED_PROSE_SOURCES), density
# ranged from ~0.014 (one low outlier) to ~0.16, median ~0.07-0.11, while an
# EasyOCR'd government candidate-list PDF (names/genders/district labels
# with almost no punctuation) scored 0.0088 -- comfortably separated from
# even the lowest genuine-prose sample observed. MIN_WORDS_FOR_PROSE_CHECK
# exempts short documents, where a handful of words can swing the ratio on
# noise alone (a 20-word document with zero terminators isn't strong
# evidence of anything).
MIN_SENTENCE_TERMINATOR_DENSITY = 0.012
MIN_WORDS_FOR_PROSE_CHECK = 40
SENTENCE_TERMINATOR_REGEX = re.compile(r"[।॥.!?]")


def is_list_like(text: str) -> bool:
    """
    Purpose: Detect table/list-shaped text that survived every other filter
        (real Devanagari script, plausible word length, no spam repetition)
        but still isn't prose -- the case that motivated this check was
        EasyOCR reading a government candidate-list PDF as a run of names,
        genders, and district labels: technically well-formed Devanagari
        text with essentially no sentence structure. The signal is
        sentence-final punctuation (।॥.!?) density across the whole
        document -- real prose, in any of this project's sources, uses
        terminators every ~10-70 words (one per sentence); a table/list has
        almost none, since names and labels aren't sentences. This replaced
        an earlier per-line heuristic (a line counts as a "fragment" if
        it's short and unpunctuated, reject if most lines are fragments)
        that measured 34% of Nepali Wikipedia as list-like on real data --
        an ordinary encyclopedia article alternates one-word section
        headings ("साहित्य", "कविता") with full paragraphs, so close to half
        its *lines* can legitimately be short headings without the article
        being remotely list-shaped. Document-wide punctuation density
        sidesteps that failure mode entirely, since headings are a handful
        of words against a document's total word count either way. See
        MIN_SENTENCE_TERMINATOR_DENSITY's definition for the calibration
        data behind the threshold.
    Parameters:
        text: Cleaned document text.
    Return: True if the document looks like a table/list rather than prose.
    """
    words = text.split()
    if len(words) < MIN_WORDS_FOR_PROSE_CHECK:
        return False

    density = len(SENTENCE_TERMINATOR_REGEX.findall(text)) / len(words)
    return density < MIN_SENTENCE_TERMINATOR_DENSITY
