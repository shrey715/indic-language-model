"""
wikitext_cleaner.py

Purpose: Pure wikitext-to-plain-text parsing logic for Wikipedia dump
extraction, split out from downloader.py/extract.py since it has no I/O or
network dependencies of its own -- just regex-based markup stripping -- and
is independently testable/reusable as a result.

Usage:
    from scripts.collection.wikipedia.wikitext_cleaner import WikitextCleaner
    plain_text = WikitextCleaner.clean(raw_wikitext)
"""

from __future__ import annotations

import re


class WikitextCleaner:
    """
    Purpose: Regex-based streaming wikitext cleaner for Devanagari Wikipedia
        text -- strips markup down to plain prose.
    Parameters: N/A (classmethod-only utility class).
    Return: N/A.
    """

    REDIRECT_PATTERNS = re.compile(
        r"#(?:REDIRECT|पुनर्निर्देशन|अनुप्रेषित|पुनर्प्रेषण)\b", re.IGNORECASE
    )

    @classmethod
    def clean(cls, raw_wikitext: str) -> str:
        """
        Purpose: Strip wikitext markup down to plain prose, in order:
            (1) XML/HTML comments; (2) <ref> tags and contents; (3) other
            markup tags (tables, galleries, math, source, style) and any
            remaining HTML tags; (4) MediaWiki tables ({| ... |}); (5) nested
            templates ({{ ... }}), removed iteratively until stable since
            infobox-heavy articles can nest well past a handful of levels;
            (6) File/Image/Category links; (7) internal links, resolved to
            their anchor text; (8) external links, resolved to their anchor
            text; (9) section headers (== Title == -> Title); (10) bold/italic
            apostrophe markup; (11) whitespace and blank-line normalization,
            dropping list/table markup lines.
        Parameters:
            raw_wikitext: Raw <text> content from one <page> in the XML dump.
        Return: Cleaned plain-text string.
        """
        if not raw_wikitext:
            return ""

        text = raw_wikitext

        text = re.sub(r"<!--[\s\S]*?-->", "", text)

        text = re.sub(r"<ref[^>]*?>[\s\S]*?</ref>", "", text, flags=re.IGNORECASE)
        text = re.sub(r"<ref[^>]*?/>", "", text, flags=re.IGNORECASE)

        text = re.sub(
            r"<(gallery|math|source|code|pre|style|script)[^>]*?>[\s\S]*?</\1>",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"</?[a-zA-Z][^>]*?>", "", text)

        text = re.sub(r"\{\|[\s\S]*?\|\}", "", text)

        for _ in range(50):
            new_text = re.sub(r"\{[^{}]*\}", "", text)
            if new_text == text:
                break
            text = new_text

        # [^\]]* would stop at the *first* "]]" it meets, which is often a
        # nested wikilink inside the image's own caption (e.g.
        # "[[चित्र:x.jpg|thumb|[[साहित्य]] बारेमा]]") rather than the File/
        # Image link's real closing "]]" -- confirmed on real data: this
        # left orphaned "]]" and trailing caption fragments in extracted
        # Wikipedia text (caught downstream by quality_filters's Devanagari
        # allow-list, which strips "]" as disallowed punctuation, but the
        # leak indicates the wikitext parser itself wasn't fully stripping
        # markup, which is worth fixing at the source rather than relying on
        # downstream cleanup to mask it). The alternation lets one level of
        # nested "[[...]]" appear inside the caption -- the realistic case
        # for MediaWiki image captions -- before requiring the real closing
        # "]]".
        text = re.sub(
            r"\[\[(?:File|Image|चित्र|फाइल|श्रेणी|वर्ग):(?:[^\[\]]|\[\[[^\[\]]*\]\])*\]\]",
            "",
            text,
            flags=re.IGNORECASE,
        )

        text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", text)

        text = re.sub(r"\[https?://[^\s\]]+(?:\s+([^\]]+))?\]", r"\1", text)

        text = re.sub(r"={2,6}\s*(.*?)\s*={2,6}", r"\1", text)

        text = re.sub(r"'{2,5}", "", text)

        lines = [line.strip() for line in text.splitlines()]
        cleaned_lines = [l for l in lines if l and not l.startswith(("*", "#", ":", ";", "|"))]
        final_text = "\n".join(cleaned_lines)
        return re.sub(r"\n{2,}", "\n\n", final_text).strip()
