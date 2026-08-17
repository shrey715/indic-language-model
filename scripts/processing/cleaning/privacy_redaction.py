"""
privacy_redaction.py (scripts.processing.cleaning)

Purpose: Redact direct contact information (phone numbers) from cleaned
text before it enters the corpus -- a privacy safety net alongside the
existing quality/language/fluency filters, none of which are privacy checks
and none of which would reliably catch this content as a side effect.

Scope, deliberately narrow:
  - Phone numbers: a length-bounded run of Devanagari digits is redacted
    regardless of surrounding words -- phone-number-shaped digit runs carry
    no useful linguistic signal for a pretraining corpus either way, so a
    few false positives (see below) cost nothing.
  - Email addresses: NOT handled here -- already fully destroyed upstream
    by devanagari_filter.strip_to_devanagari's Latin-script allow-list
    (an email's local-part/domain/@ all fall outside the Devanagari
    allow-list) and its URL strip (catches mailto: links too). Verified,
    not assumed -- see test_privacy_redaction.py.
  - Physical addresses: explicitly OUT OF SCOPE. Devanagari street
    addresses have no reliable structural signal a regex can key on (no
    "@", no digit-run-length pattern the way phone numbers have) -- would
    need a trained NER model, which this project doesn't have for Hindi or
    Nepali. Left undone rather than pretending a weak heuristic covers it.

Must run after normalization.normalize_unicode_and_digits() -- this module
only matches Devanagari digits (०-९), relying on normalization having
already canonicalized every Western digit before this stage ever sees the
text (unlike devanagari_filter.py, which keeps a defensive ASCII-digit
fallback since it can run earlier in some call paths).

False-positive tradeoff: a bare, unpunctuated long statistic (population
counts, budget figures) that happens to land in the same 8-13 digit range
as a phone number will also get redacted. Comma is deliberately excluded
from the separator set so comma-grouped statistics ("१०,००,०००") mostly
survive, but this isn't perfect -- accepted, since losing an occasional
un-redacted number costs far less than a missed phone number.

Usage:
    from scripts.processing.cleaning.privacy_redaction import redact_phone_numbers
"""

from __future__ import annotations

import re

DEVANAGARI_DIGIT = "०-९"

# A phone-number-shaped run: 8-13 Devanagari digits, allowing a single
# space/hyphen between any two digits (covers grouped formats like
# "९८५१-२३४५६७" or a leading country code like "+९१ ९८५१२३४५६७"), and an
# optional leading "+". Comma is deliberately not an allowed separator --
# see module docstring's false-positive tradeoff note.
PHONE_REGEX = re.compile(rf"\+?(?:[{DEVANAGARI_DIGIT}][-\s]?){{7,12}}[{DEVANAGARI_DIGIT}]")


def redact_phone_numbers(text: str) -> str:
    """
    Purpose: Replace phone-number-shaped digit runs with a space -- the
        same "replace, don't delete" convention devanagari_filter.py uses
        for every other kind of removed content, so redaction doesn't glue
        two words together, and no out-of-distribution placeholder token
        (e.g. "[PHONE]") gets injected into the training corpus.
    Parameters:
        text: Already-normalized, already-Devanagari-filtered text (digits
            must already be canonicalized to Devanagari -- see module docstring).
    Return: Text with phone-number-shaped spans replaced by a space.
    """
    return PHONE_REGEX.sub(" ", text)
