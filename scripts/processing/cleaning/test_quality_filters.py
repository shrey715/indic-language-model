"""
test_quality_filters.py (scripts.processing.cleaning)

Purpose: Regression checks for quality_filters.clean_record against artifact
classes confirmed present in the real raw data by direct inspection (not
assumed): literal escape sequences (backslash + letter, found in 32,819 of
~1.33M lines of the raw Sangraha Nepali download), raw control characters,
HTML numeric entities, Latin-script mixing (found in ~10% of a 200k-line
Nepali sample), and table/list-shaped OCR output (a real government
candidate-list PDF once read by EasyOCR one table cell per line, before the
government-PDF collection pipeline was removed -- kept here as a synthetic
regression case since is_list_like still needs to catch this shape,
regardless of whether this project currently collects PDFs). See
report/phase1/data_pipeline.tex, Cleaning section, for the full
data-sampling counts behind the other cases.

These exist mainly to pin the *ordering* invariant that makes entity
decoding work: html.unescape() must run before the Devanagari allow-list
strips everything non-Devanagari, otherwise "&#2361;" would either survive
as literal garbage or get torn apart character-by-character instead of
decoding to the real character it represents (see
scripts/processing/cleaning/normalization.py's module docstring for the
full ordering rationale).

Usage:
    uv run scripts/processing/cleaning/test_quality_filters.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

from scripts.processing.common.records import Record
from scripts.processing.cleaning.quality_filters import clean_record


def check(name: str, text: str, expect_contains=None, expect_not_contains=None, min_words: int = 3, language: str = "nepali") -> None:
    """
    Purpose: Run clean_record on one input and assert it was accepted and
        matches the expected before/after content.
    Parameters:
        name: Short label for this check, printed on success and included in failure messages.
        text: Raw input text to clean.
        expect_contains: Optional substring that must be present in the cleaned output.
        expect_not_contains: Optional list of substrings that must NOT be present in the cleaned output.
        min_words: min_words threshold passed through to clean_record.
        language: Record.language to clean against ("hindi" or "nepali").
    Return: None (raises AssertionError on failure).
    """
    record = Record(text=text, language=language, provenance="downloaded", source="test")
    cleaned, reason = clean_record(record, min_words=min_words)
    assert cleaned is not None, f"[{name}] unexpectedly rejected: {reason}"
    out = cleaned.text
    if expect_contains:
        assert expect_contains in out, f"[{name}] expected {expect_contains!r} in output, got {out!r}"
    if expect_not_contains:
        for bad in expect_not_contains:
            assert bad not in out, f"[{name}] found forbidden {bad!r} in output: {out!r}"
    print(f"  PASS  {name}")


def check_rejected(name: str, text: str, expect_reason: str, min_words: int = 3, language: str = "nepali") -> None:
    """
    Purpose: Run clean_record on one input and assert it was rejected with
        the expected reason -- the rejection counterpart to check().
    Parameters:
        name: Short label for this check, printed on success and included in failure messages.
        text: Raw input text to clean.
        expect_reason: Rejection reason clean_record must return.
        min_words: min_words threshold passed through to clean_record.
        language: Record.language to clean against ("hindi" or "nepali").
    Return: None (raises AssertionError on failure).
    """
    record = Record(text=text, language=language, provenance="downloaded", source="test")
    cleaned, reason = clean_record(record, min_words=min_words)
    assert cleaned is None, f"[{name}] expected rejection but was accepted: {cleaned.text!r}"
    assert reason == expect_reason, f"[{name}] expected reason {expect_reason!r}, got {reason!r}"
    print(f"  PASS  {name}")


def main() -> None:
    """
    Purpose: CLI entry point -- runs every regression check and prints a summary.
    Parameters: None.
    Return: None (raises AssertionError on the first failing check).
    """
    print("quality_filters.clean_record regression checks:")

    check(
        "literal backslash-n does not leak into output",
        "पहिलो वाक्य ।\\nदोस्रो वाक्य पनि यहाँ लामो र स्पष्ट रूपमा लेखिएको छ।",
        expect_not_contains=["\\n", "\\", "n"],
    )

    check(
        "raw control character is stripped",
        "सेट गुप्तिकरण डिजिटल प्रमाणपत्र र डिजिटल \x02 बसालेका कम्प्युटर मा स्थापित सफ्टवेयर हरु राम्रो सँग काम गर्दैनन्।",
        expect_not_contains=["\x02"],
    )

    check(
        "HTML numeric entity decodes to the real character",
        "यो एउटा &#2361;िन्दी शब्द हो र यसलाई ठीक तरिकाले पढ्नु पर्छ भनेर सबैलाई थाहा छ।",
        expect_contains="हिन्दी",
    )

    check(
        "Latin/English words and empty parens are stripped",
        "काठमाडौं । एनसेल (Ncell) आजियाटा लिमिटेडको नयाँ प्रमुख कार्यकारी अधिकृत (CEO) तथा प्रबन्ध सञ्चालक पदमा नियुक्त भएका छन् ।",
        expect_not_contains=["Ncell", "CEO", "( )"],
    )

    check(
        "Western digits are canonicalized to Devanagari numerals, not dropped",
        "सन् 2082 मा जम्मा 15000 जनाले फारम भरेका थिए र नतिजा राम्रो देखियो।",
        expect_contains="२०८२",
        expect_not_contains=["2082", "15000", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
    )

    check_rejected(
        # Real EasyOCR output for a Nepal National Statistics Office
        # candidate-list PDF, from when this project still collected
        # government PDFs (that pipeline has since been removed) --
        # names, genders, and district labels concatenated by OCR's
        # paragraph grouping, with almost no sentence-final punctuation.
        "OCR'd table (candidate name/gender/district list) is rejected as list-like, not prose",
        "डै &ढै नेपाल सरकार तशा मत्त्रिपरिणदुको राष्ट्रिय तथ्याङ्क कावांलय\n"
        "राष्ट्रिय आथिक गणना, २०८२ को डाटा इन्ट्रि अपरेटर पदमा सिफारिस (सफल) भएका तथा वैकल्पिक उम्मेदवारको नामावली\n"
        "सिफारिस गरिएको पदः डाटा इन्ट्रि अपरेटर\nसिफारस\nउम्मेदवारको नाम, थर\nबाबुको नाम थर\nठेगाना\nक.सं.\n"
        "आशिष सिग्देल २ सुवाश मैनाली ३ ऋषिकेश सिंह ४ समर्पण घिमिरे ५ अरविन्द प्रसाद जैसवाल\nपुरुष\n"
        "केदार प्रसाद सिग्देल बद्री मैनाली\nबर्दिया\nपुरुष\nकाभ्रपलाञ्चाक\nपुरुष\n"
        "ललित कुमार सिंह गनगाई प्रसाद घिमिरे महेन्द्र साह कलवार\nमोरङ\nपुरुष\nकाभ्रपलाञ्चाक\nपुरुष\n"
        "रौतहट ललितपुर ललितपुर पांचथर सिन्धुपाल्चोक गोरखा\n६ स्मृति श्रेष्ठ\nमहिला\nरोशन श्रेष्ठ\n"
        "सौरव सिजापति\nपुरुष\nव नारायण सिजापति\n"
        "निरज ढकाल कृतिका सापकोटा १० आदर्श भट्ट ११ नरेन नाथ उप्रेती १२ रोजिना बिष्ट\nपुरुष\n"
        "जिवन कुमार ढकाल महिला कुमार सापकोटा पुरुष थिर प्रसाद भट्ट पुरुष माधव नाथ उप्रेती महिला बिनोद बिष्ट\n"
        "काठमाडा\nललितपुर मुगु\n१३ सम्राट मल्ल\nपुरुष\n"
        "नृपेन्द्र बहादुर मल्ल पुरुष कृष्ण बहादुर भण्डारी क्षेत्री महिला राधेश्याम मुस्याख्वा पुरुष घन श्याम भण्डारी पुरुष राम दिनेश राय महिला इन्द्र प्रसाद लामिछाने\n"
        "१४ सन्देश भण्डारी\nदाङ\n"
        "१५ अलिना मुस्याख्वा १६ युवराज भण्डारी १७ घनश्याम सिंह यादव १८ देब्यानी लामिछाने\n"
        "भक्तपुर गुल्मी सर्लाही\nसिन्धुली मोरङ\n१९ प्रविन कट्टेल\nरविन कट्टेल\n"
        "२० जुनु सुकुभट्टु २१ सविन फुयल २२ अनुरोध पौडेल २३ विपना चौधरी\n"
        "महिला सिताराम सुकुभट्टु पुरुष तारानाथ फुयल पुरुष गणेश प्रसाद पौडेल महिला धनिराम चौधरी\n"
        "भक्तपुर सुनसरी\nझापा\nकेलाली",
        expect_reason="list_like_not_prose",
    )

    check(
        "genuine prose with a few short heading lines is not mistaken for a list",
        "प्रा. डा. विश्वनाथ पौडेल गभर्नर\n"
        "मौद्रिक नीति\n"
        "यस बैंकले विभिन्न मौद्रिक उपकरण प्रयोग गरी बैकिङ प्रणालीको तरलता व्यवस्थापन गरेको छ । "
        "संरचनागत प्रकृतिको तरलता व्यवस्थापनलाई प्रभावकारी बनाउन नेपाल राष्ट्र बैंकले ऋणपत्र जारी गर्ने व्यवस्था पुनः सुरु गरेको छ ।\n"
        "आर्थिक वर्ष २०८२/८३ को आठ महिनामा निक्षेप सङ्कलन बोलकबोलमार्फत उल्लेख्य रूपमा वृद्धि भएको छ र यसले समग्र तरलता अवस्थालाई सहज बनाएको छ ।\n"
        "यसैगरी विदेशी विनिमय सञ्चिति पनि सन्तोषजनक अवस्थामा रहेको छ र आयात व्यापार क्रमशः सामान्य अवस्थामा फर्किंदै गएको देखिन्छ ।\n"
        "समग्रमा अर्थतन्त्रका सूचकहरू सकारात्मक दिशामा गतिशील रहेका छन् र आगामी दिनमा थप सुधार हुने अपेक्षा गरिएको छ ।\n"
        "यस सन्दर्भमा बैंकले सरोकारवाला निकायसँग निरन्तर सम्पर्क र समन्वय कायम गरिरहेको जानकारी गराउन चाहन्छु ।",
    )

    check_rejected(
        # Real Hindi Wikipedia article ("हम होंगे कामयाब" -- "We Shall
        # Overcome"), scored by the real fastText LID model at >0.95
        # confidence for "hi". Mislabeled here as language="nepali" to
        # simulate a genuine collection-side language leak.
        "confidently Hindi text mislabeled as nepali is rejected as wrong_language",
        "हम होंगे कामयाब\nहम होंगे कामयाब ( का गिरिजा कुमार माथुर द्वारा किया गया हिंदी भावानुवाद) एक प्रतिरोध गीत है। "
        "यह गीत बीसवीं सदी में नागरिक अधिकार आंदोलन का प्रधान स्वर बना। इस गीत को आमतौर पर \" ' \" (\"आई विल ओवरकम सम डे\") से "
        "काव्यावतरित माना जाता है, जो चार्ल्स अल्बर्ट टिंडले द्वारा गाया गया था और जिसे १९०० में पहली बार प्रकाशित किया गया था।\nसन्दर्भ",
        expect_reason="wrong_language",
    )

    check(
        # Real Nepali Wikipedia stub ("भूगोल" -- "Geography") that the LID
        # model's top prediction is "hi" for, but only at 0.41 confidence
        # (see language_id.py's Calibration section) -- a genuinely Nepali,
        # if formulaic, short article, and exactly the false-positive
        # DEFAULT_REJECT_CONFIDENCE exists to not punish.
        "genuinely Nepali but low-LID-confidence stub is NOT rejected as wrong_language",
        "भूगोल\nभूगोल दुई शब्द भू अनि गोलबाट मिलेर बनेको छ, अर्थात गोलो भूमि अथवा जमीन/पृथ्वी। ग्रीस भाषाका दुई शब्द र बाट "
        "अङ्ग्रेजी शब्द बनेको हो।\nपृथ्वी, भूमि र पृथ्वीमाथी अथवा पृथ्वी मुनी रहेको विभिन्न अवयव र तत्वहरूको विश्लेशण गराउने शास्त्र "
        "नै भूगोल शास्त्र अथवा भूगोल भनिन्छ। अङ्ग्रेजीमा भूगोललाई भनिन्छ। शब्दले नै स्पष्ट पारेको छ अर्थात भूमि अर्थात अध्ययन। "
        "भूमिको अध्ययनलाई भूगोल भनिएको छ। भूगोलको अध्ययनमा नदी-नाला, पहाड-झरना, माटो-जंगल, ढुंगा-मूढा आदि आउदछन।\n"
        "ती विषयहरूलाई विभिन्न शीर्षकमा अध्ययन गरिन्छ।",
    )

    print("All checks passed.")


if __name__ == "__main__":
    main()
