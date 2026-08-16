"""
publishers.py (scripts.collection.government_pdfs)

Purpose: Configuration data shapes for government/institutional PDF sources
-- which publishers are configured and where to discover their PDFs from.
Split out from the combined collect_government_pdfs.py so publisher
configuration is reviewable independent of the discovery/download logic
that consumes it.

Nepal Rastra Bank and Nepal's National Statistics Office were confirmed live
(clean robots.txt, no AI-bot blocks, real WordPress/CMS sitemap or category
listings) during source discovery on 2026-08-15. Nepal's Ministry of Home
Affairs (moha_nepal) added 2026-08-16 on the same basis.

Access note: several central Indian government domains (RBI, PIB, NITI
Aayog, India Budget, MoHFW) returned Akamai/Azure WAF "Access Denied" pages
to a research User-Agent, even from an IIIT-H academic network IP (re-tested
2026-08-16, not just the original sandbox IP) -- this reads as User-Agent-
based bot-management rather than IP/datacenter reputation blocking: a
browser-spoofed User-Agent gets through for some of these (MoHFW has an open
robots.txt "Allow: /", India Budget has no robots.txt and returns 200), but
NITI Aayog and RBI's /robots.txt path specifically stay blocked either way.
Whether browser-UA-spoofing is an acceptable compliance approach for this
project has not been decided -- these domains stay unconfigured here (real
robots.txt-based consent, not UA-spoofing, is the bar for a source to belong
in PUBLISHERS) until that's resolved.

Usage:
    from scripts.collection.government_pdfs.publishers import PUBLISHERS, PublisherConfig, DownloadRecord
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class PublisherConfig:
    """
    Purpose: One government/institutional PDF source -- domain, seed pages
        to discover PDF links from, and crawl politeness settings.
    Parameters: N/A (dataclass; fields below double as constructor args).
    Return: N/A.
    """

    name: str
    language: str
    domain: str
    seed_pages: List[str]
    crawl_delay: float = 2.0


PUBLISHERS: Dict[str, PublisherConfig] = {
    "nrb_nepal": PublisherConfig(
        name="nrb_nepal",
        language="nepali",
        domain="www.nrb.org.np",
        seed_pages=[
            "https://www.nrb.org.np/category/annual-reports/annual-reports-nepali/",
            "https://www.nrb.org.np/category/monetary-policy/monetary-policy-nepali/",
            "https://www.nrb.org.np/category/economic-review/",
            "https://www.nrb.org.np/category/financial-stability-report/",
            "https://www.nrb.org.np/category/reports/",
            "https://www.nrb.org.np/category/study-reports/",
            "https://www.nrb.org.np/category/economic-activity-reports/",
            "https://www.nrb.org.np/category/economic-activities-study-reports/",
            "https://www.nrb.org.np/category/special-publications/",
            "https://www.nrb.org.np/category/anniversary-publications/",
            "https://www.nrb.org.np/category/golden-jubilee-publications/",
            "https://www.nrb.org.np/category/erd-macroeconomic-reports/",
            "https://www.nrb.org.np/category/annual-supervision-report/",
            "https://www.nrb.org.np/category/sources-uses-and-progress-report/",
        ],
        crawl_delay=2.0,
    ),
    "nso_nepal": PublisherConfig(
        name="nso_nepal",
        language="nepali",
        domain="nsonepal.gov.np",
        seed_pages=[
            "https://nsonepal.gov.np/category/publication/",
        ],
        crawl_delay=10.0,
    ),
    "moha_nepal": PublisherConfig(
        name="moha_nepal",
        language="nepali",
        domain="moha.gov.np",
        # robots.txt confirmed open (2026-08-16): "User-agent: * / Disallow:"
        # (blank Disallow = fully open), no Crawl-delay, no AI-bot rules.
        # Real Nepali-language PDF publications confirmed directly (annual
        # progress reports, drug-control journal, code of conduct, etc.),
        # not assumed from page titles alone. Excludes purely
        # administrative/non-content pages found on the same site (tender,
        # holidays, video-gallery, sanction-list) in favor of pages
        # confirmed or likely to hold substantive Nepali prose documents.
        seed_pages=[
            "https://moha.gov.np/page/publication-1",
            "https://moha.gov.np/page/disaster",
            "https://moha.gov.np/page/drug-control",
            "https://moha.gov.np/page/act-regulation",
            "https://moha.gov.np/page/action-plan-guideline",
            "https://moha.gov.np/page/annual-progress-report-2079",
            "https://moha.gov.np/page/progress-report-2105",
            "https://moha.gov.np/page/trimester-progress-report-2",
            "https://moha.gov.np/page/national-action-plan",
            "https://moha.gov.np/page/strategy",
            "https://moha.gov.np/page/directive-framework",
            "https://moha.gov.np/page/press-release",
        ],
        crawl_delay=2.0,
    ),
}


@dataclass
class DownloadRecord:
    """
    Purpose: One manifest entry describing a single downloaded PDF.
    Parameters: N/A (dataclass; fields below double as constructor args).
    Return: N/A.
    """

    url: str
    publisher: str
    language: str
    local_path: str
    discovered_from: str
    bytes_written: int
    fetched_at: str


def manifest_key(publisher: str, local_path: str) -> str:
    """
    Purpose: Build a machine-independent lookup key for a manifest entry or
        an on-disk PDF path -- "<publisher>/<filename>" -- rather than
        relying on a manifest entry's recorded absolute local_path, which is
        only valid on the machine that ran collect.py. That assumption
        already broke once: this project moved from a sandbox environment to
        IIIT-H's Ada cluster, and download_manifest.jsonl still carried the
        sandbox's absolute paths (e.g.
        "/home/kinomorph/Documents/.../nrb_nepal/foo.pdf"), which never
        matched the new machine's paths -- every PDF silently failed the old
        exact-string lookup and got skipped with "not in
        download_manifest.jsonl", including on a real run, not just in
        --dry-run. Publisher + filename is stable across machines since
        collect.py names files by their remote basename.
    Parameters:
        publisher: Publisher key (matches the download subdirectory name).
        local_path: A local_path value, from either the manifest or a freshly-resolved Path.
    Return: "<publisher>/<filename>" string.
    """
    return f"{publisher}/{Path(local_path).name}"


def load_download_manifest(gov_pdf_dir: Path) -> Dict[str, Dict[str, Any]]:
    """
    Purpose: Load collect.py's download_manifest.jsonl into a lookup keyed
        by manifest_key(publisher, filename) -- not the raw local_path,
        which is a stale absolute path from whatever machine originally ran
        the download (see manifest_key's docstring) -- so downstream
        extraction (extract_text.py, ocr.py) can recover each PDF's source
        URL and publisher.
    Parameters:
        gov_pdf_dir: <lang>/data/raw/manual/government_pdf directory.
    Return: Dict of {manifest_key: manifest_entry_dict}.
    """
    manifest_path = gov_pdf_dir / "download_manifest.jsonl"
    lookup: Dict[str, Dict[str, Any]] = {}
    if not manifest_path.exists():
        return lookup
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            lookup[manifest_key(entry.get("publisher", "unknown"), entry["local_path"])] = entry
    return lookup
