"""
search.py (scripts.collection.archive_org)

Purpose: Discover Internet Archive item identifiers for Devanagari-script
text content, filtered by language. Split out from collect.py since
discovery (the search API) is a separable concern from fetching and
filtering each item's text.

Two search strategies, for two different reliability profiles:

search_dli_identifiers -- restricted to the genuine Digital Library of India
namespace ("in.ernet.dli.*" identifier prefix). archive.org also has a
"collection:digitallibraryindia" *tag*, but that tag is polluted with
unrelated community uploads (verified directly: sampling it returned
personal photo albums and audio recordings, mostly tagged language:san, not
scanned Hindi books) -- collection tags on archive.org are user-editable and
not curated. The genuine DLI corpus (scanned by the actual India-government-
backed Digital Library of India project, originally hosted at dli.ernet.in)
uses the "in.ernet.dli.*" identifier prefix specifically, which is not
user-assignable. Confirmed on real items (e.g. in.ernet.dli.2015.345842,
"Vidhyapati Thakur") -- a genuine 527KB OCR text file, real Devanagari
prose: 45,735 Hindi items, only 12 Nepali (DLI is India-government-run, so
near-zero Nepali content is expected, not a bug).

search_broad_identifiers -- archive-wide, not namespace-restricted. Only
useful where DLI coverage is negligible (i.e. Nepali): naive
"language:(Hindi)" search terms mismatched wildly against reality --
"mediatype:texts AND language:(Hindi)" archive-wide returns ~676K results,
but sampling the actual top results showed spam-pattern identifiers (random
alphanumeric strings) with zero text files -- Internet Archive allows open
uploads, and enough Hindi search visibility exists to attract bad-faith
uploads. The Nepali equivalent ("language:nep", 1,627 items) was sampled and
found to be genuine small-scale community content instead (real booklets,
magazines, school materials with real titles) -- a rarer language attracts
far less spam. Even so, this is a broad, uncurated pool: unlike
search_dli_identifiers, callers MUST apply full post-fetch quality filtering
(word count, Devanagari ratio) rather than trusting the language tag alone.

Deep pagination: archive.org's advancedsearch.php JSON endpoint caps
start+rows pagination at a 10,000-result depth limit (confirmed: requesting
start=10000 returns a DEEP_PAGING error). The Scraping API
(services/search/v1/scrape) uses cursor-based pagination instead, with no
such cap -- required here since Hindi's DLI query alone has 45,735 matching
items, well past the depth limit.

Usage:
    from scripts.collection.archive_org.search import search_dli_identifiers, search_broad_identifiers
"""

from __future__ import annotations

import logging
from typing import Generator, Optional

import requests

logger = logging.getLogger("ArchiveOrgSearch")

SCRAPE_API = "https://archive.org/services/search/v1/scrape"
REQUEST_TIMEOUT = 30
SCRAPE_PAGE_SIZE = 1000  # API minimum is 100; larger pages mean fewer round trips for a 45k-item scan

# Internet Archive language codes (3-letter, MARC-ish) for the languages
# this project cares about -- confirmed against real query results, not
# assumed (see module docstring).
LANG_TO_ARCHIVE_CODE = {"hindi": "hin", "nepali": "nep"}


def _scrape_identifiers(
    query: str, session: requests.Session, max_results: Optional[int] = None
) -> Generator[str, None, None]:
    """
    Purpose: Cursor-paginate archive.org's Scraping API for one query,
        yielding item identifiers as they arrive. Shared pagination
        machinery underneath search_dli_identifiers and
        search_broad_identifiers, which differ only in the query string.
    Parameters:
        query: archive.org Scraping API query string.
        session: Shared requests.Session.
        max_results: Optional cap on identifiers yielded (for testing); None means all.
    Return: Generator of archive.org identifier strings.
    """
    cursor = None
    yielded = 0

    while True:
        params = {"q": query, "fields": "identifier", "count": SCRAPE_PAGE_SIZE}
        if cursor:
            params["cursor"] = cursor
        resp = session.get(SCRAPE_API, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()

        items = data.get("items", [])
        if not items:
            break

        for item in items:
            identifier = item.get("identifier")
            if not identifier:
                continue
            yield identifier
            yielded += 1
            if max_results and yielded >= max_results:
                return

        cursor = data.get("cursor")
        if not cursor:
            break


def search_dli_identifiers(
    lang: str, session: requests.Session, max_results: Optional[int] = None
) -> Generator[str, None, None]:
    """
    Purpose: Stream every genuine-DLI (in.ernet.dli.* prefixed) item
        identifier tagged with one language. See module docstring for why
        this namespace restriction matters.
    Parameters:
        lang: Language name ("hindi" or "nepali").
        session: Shared requests.Session.
        max_results: Optional cap on identifiers yielded (for testing); None means all.
    Return: Generator of archive.org identifier strings.
    """
    archive_code = LANG_TO_ARCHIVE_CODE[lang]
    query = f"identifier:in.ernet.dli.* AND language:{archive_code}"
    yield from _scrape_identifiers(query, session, max_results)


def search_broad_identifiers(
    lang: str, session: requests.Session, max_results: Optional[int] = None
) -> Generator[str, None, None]:
    """
    Purpose: Stream every archive.org text item tagged with one language,
        archive-wide -- not restricted to the genuine-DLI namespace. See
        module docstring for why this is only appropriate for languages
        with negligible DLI coverage (Nepali, not Hindi) and why callers
        must apply full post-fetch quality filtering rather than trusting
        the language tag alone.
    Parameters:
        lang: Language name (must have negligible DLI coverage to be worth using this at all; only "nepali" is expected in practice).
        session: Shared requests.Session.
        max_results: Optional cap on identifiers yielded (for testing); None means all.
    Return: Generator of archive.org identifier strings.
    """
    archive_code = LANG_TO_ARCHIVE_CODE[lang]
    query = f"mediatype:texts AND language:{archive_code}"
    yield from _scrape_identifiers(query, session, max_results)
