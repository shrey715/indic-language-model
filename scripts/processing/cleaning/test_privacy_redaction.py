"""
test_privacy_redaction.py (scripts.processing.cleaning)

Purpose: Regression checks for privacy_redaction.redact_phone_numbers, plus
a check that confirms (rather than assumes) email addresses are already
destroyed upstream by devanagari_filter.strip_to_devanagari -- both claims
made in privacy_redaction.py's module docstring.

Usage:
    uv run pytest scripts/processing/cleaning/test_privacy_redaction.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

from scripts.processing.cleaning.privacy_redaction import redact_phone_numbers
from scripts.processing.cleaning.quality_filters import clean_record
from scripts.processing.common.records import Record


def test_bare_ten_digit_number_is_redacted():
    text = redact_phone_numbers("उहाँलाई ९८५१२३४५६७ मा सम्पर्क गर्नुहोस्।")
    assert "९८५१२३४५६७" not in text
    assert "उहाँलाई" in text and "सम्पर्क" in text


def test_hyphenated_number_with_country_code_is_redacted():
    text = redact_phone_numbers("फोन: +९१-९८५१-२३४५६७ पर कॉल करें")
    assert "९८५१" not in text
    assert "२३४५६७" not in text
    assert "फोन" in text and "कॉल" in text


def test_comma_grouped_statistic_survives():
    text = "जनसंख्या १०,००,००० रहेको छ।"
    assert redact_phone_numbers(text) == text


def test_plain_four_digit_year_survives():
    text = "वर्ष २०८२ मा यो भएको थियो।"
    assert redact_phone_numbers(text) == text


def test_bare_long_statistic_is_a_known_accepted_false_positive():
    # Documented tradeoff in privacy_redaction.py's module docstring: an
    # unpunctuated statistic in the same digit-count range as a phone
    # number also gets redacted. Pinned here so a future change to the
    # regex's bounds is a deliberate choice, not a silent behavior change.
    text = redact_phone_numbers("बजेट १२५०००००० रुपैयाँ छ।")
    assert "१२५०००००० " not in text


def test_email_address_is_already_destroyed_upstream_by_clean_record():
    # Not redact_phone_numbers' job -- confirms the module docstring's claim
    # that devanagari_filter.strip_to_devanagari already handles this.
    record = Record(
        text="सम्पर्क गर्नुहोस् john.doe@example.com मा वा हाम्रो वेबसाइट https://example.com मा जानुहोस्। "
             "यो एउटा लामो र स्पष्ट वाक्य हो जुन न्यूनतम शब्द सीमा पूरा गर्नको लागि पर्याप्त शब्दहरू समावेश गर्दछ।",
        language="nepali", provenance="downloaded", source="test",
    )
    cleaned, reason = clean_record(record)
    assert cleaned is not None, f"unexpectedly rejected: {reason}"
    assert "@" not in cleaned.text
    assert "example" not in cleaned.text
    assert "john" not in cleaned.text.lower()
