"""
collect.py (scripts.collection.government_pdfs)

Purpose: Discover and download PDF documents (annual reports, policy
publications) from robots-compliant government/institutional sources, for
the manual-collection quota (see docs/directive_phase1.md section 3 and
report/phase1/data_pipeline.tex). This script only discovers and downloads
raw PDFs; embedded-text extraction and OCR happen separately in
extract_text.py / ocr.py so a discovery/download run never has to re-fetch a
file just because the extraction logic changed.

Compliance policy (matches the project's established manual-collection
source policy from docs/directive_phase1.md section 3): a publisher is only
added to publishers.PUBLISHERS if it independently passes a live robots.txt
check -- RobotsChecker.check() re-verifies this on every run rather than
trusting a hardcoded assumption -- for this crawler's own User-Agent, and
does not disallow any named AI-training bot token with a blanket
"Disallow: /". See publishers.py's module docstring for which sources are
configured and why others aren't (yet).

Usage:
    uv run scripts/collection/government_pdfs/collect.py --publisher nrb_nepal --dry-run
    uv run scripts/collection/government_pdfs/collect.py --publisher nrb_nepal --limit 5
    uv run scripts/collection/government_pdfs/collect.py --audit
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import argparse
import json
import logging
import re
import time
import urllib.parse
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import requests
from bs4 import BeautifulSoup

from scripts.common.paths import get_repo_root
from scripts.collection.common.compliance import USER_AGENT, RobotsChecker
from scripts.collection.government_pdfs.publishers import PUBLISHERS, PublisherConfig, DownloadRecord

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("GovPDFCollector")

REQUEST_TIMEOUT = 15
MAX_SECONDARY_PAGES = 15


def _fetch_links(url: str, session: requests.Session, domain: str) -> Optional[Tuple[List[str], List[str]]]:
    """
    Purpose: Fetch one page and split its outbound links into direct PDF
        links and same-domain HTML links worth crawling further, handling
        both HTML listing pages and XML sitemaps by actual Content-Type
        (not just the seed URL's own file extension, since a sitemap's
        <loc> entries are followed the same way a listing page's <a> tags are).
    Parameters:
        url: Page URL to fetch.
        session: Shared requests.Session.
        domain: Publisher's bare domain, used to keep secondary-link crawling on-site.
    Return: (pdf_links, secondary_links), or None if the page couldn't be fetched.
    """
    try:
        resp = session.get(url, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
    except requests.RequestException as e:
        logger.warning(f"Could not fetch {url}: {e}")
        return None

    is_xml = "xml" in resp.headers.get("Content-Type", "") or url.lower().endswith(".xml")
    if is_xml:
        locs = re.findall(r"<loc>([^<]+)</loc>", resp.text)
        pdf_links = [u for u in locs if u.lower().endswith(".pdf")]
        secondary = [u for u in locs if not u.lower().endswith(".pdf")]
    else:
        soup = BeautifulSoup(resp.text, "lxml")
        links = [urllib.parse.urljoin(url, a.get("href", "")) for a in soup.find_all("a", href=True)]
        pdf_links = [u for u in links if u.lower().endswith(".pdf")]
        secondary = [u for u in links if urllib.parse.urlparse(u).netloc == domain and not u.lower().endswith(".pdf")]

    return pdf_links, secondary


def discover_pdf_urls(
    config: PublisherConfig, session: requests.Session, max_secondary_pages: int = MAX_SECONDARY_PAGES
) -> List[Tuple[str, str]]:
    """
    Purpose: Crawl one publisher's seed pages (category listings or
        sitemaps) for direct PDF links, following non-PDF links one level
        deep (e.g. from a listing page into individual report pages) to find
        PDFs embedded there.
    Parameters:
        config: PublisherConfig to discover PDFs for.
        session: Shared requests.Session (connection reuse, consistent headers).
        max_secondary_pages: Cap on non-PDF links followed per seed page, to bound crawl time.
    Return: List of (pdf_url, discovered_from_url) tuples, deduplicated by pdf_url.
    """
    seen_pdfs: Dict[str, str] = {}
    # Tracked across ALL seed pages, not reset per seed page -- a template
    # link present on every listing page (e.g. moha.gov.np's language-switch
    # toggle, which 500-errors then exceeds 30 redirects on retry) would
    # otherwise get re-fetched, and re-fail the same slow way, once per seed
    # page instead of once total. Confirmed as a real cost, not a
    # theoretical one: that single broken link cost several minutes across
    # moha_nepal's 12 seed pages before this fix.
    visited_secondary: set = set()

    for seed_url in config.seed_pages:
        links = _fetch_links(seed_url, session, config.domain)
        if links is None:
            continue
        pdf_links, secondary = links
        for u in pdf_links:
            seen_pdfs.setdefault(u, seed_url)

        for page_url in secondary[:max_secondary_pages]:
            if page_url in visited_secondary:
                continue
            visited_secondary.add(page_url)
            time.sleep(config.crawl_delay)
            deeper = _fetch_links(page_url, session, config.domain)
            if deeper is None:
                continue
            more_pdfs, _ = deeper
            for u in more_pdfs:
                seen_pdfs.setdefault(u, page_url)

    return list(seen_pdfs.items())


def download_pdf(
    url: str, discovered_from: str, config: PublisherConfig, out_dir: Path, session: requests.Session
) -> Optional[DownloadRecord]:
    """
    Purpose: Download one PDF to <out_dir>/<publisher>/<safe_filename>.pdf,
        skipping the request entirely if that file already exists (cheap
        resume across runs).
    Parameters:
        url: PDF URL to download.
        discovered_from: URL of the page this PDF link was found on (provenance).
        config: PublisherConfig this PDF belongs to.
        out_dir: Base directory for downloaded PDFs (<lang>/data/raw/manual/government_pdf/).
        session: Shared requests.Session.
    Return: DownloadRecord on success, or None on failure/skip.
    """
    publisher_dir = out_dir / config.name
    publisher_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", urllib.parse.unquote(url.split("/")[-1])) or "document.pdf"
    if not safe_name.lower().endswith(".pdf"):
        safe_name += ".pdf"
    local_path = publisher_dir / safe_name

    if local_path.exists():
        logger.info(f"[{config.name}] Already have {safe_name}, skipping")
        return None

    try:
        resp = session.get(url, timeout=REQUEST_TIMEOUT, stream=True)
        resp.raise_for_status()
        with open(local_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=256 * 1024):
                if chunk:
                    f.write(chunk)
    except requests.RequestException as e:
        logger.warning(f"[{config.name}] Failed to download {url}: {e}")
        return None

    return DownloadRecord(
        url=url,
        publisher=config.name,
        language=config.language,
        local_path=str(local_path),
        discovered_from=discovered_from,
        bytes_written=local_path.stat().st_size,
        fetched_at=datetime.now(timezone.utc).isoformat(),
    )


def run_audit(publishers: Dict[str, PublisherConfig]) -> None:
    """
    Purpose: Run RobotsChecker.check() against every configured publisher
        and print PASS/FAIL, without discovering or downloading anything.
    Parameters:
        publishers: Publisher registry to audit.
    Return: None.
    """
    checker = RobotsChecker()
    for name, config in publishers.items():
        allowed, reason = checker.check(config.domain)
        status = "PASS" if allowed else "FAIL"
        logger.info(f"[{status}] {name} ({config.domain}): {reason}")


def collect_publisher(
    name: str,
    config: PublisherConfig,
    repo_root: Path,
    limit: Optional[int],
    dry_run: bool,
    max_secondary_pages: int = MAX_SECONDARY_PAGES,
) -> None:
    """
    Purpose: Run the full discover -> (compliance-gate) -> download flow for
        one publisher, writing a manifest.jsonl entry per downloaded PDF.
    Parameters:
        name: Publisher key (matches PUBLISHERS).
        config: PublisherConfig for this publisher.
        repo_root: Repository root path.
        limit: Optional cap on PDFs downloaded (discovery is not capped, so
            the true available count is still visible in --dry-run).
        dry_run: If True, discover and report but download nothing.
        max_secondary_pages: Cap on non-PDF links followed per seed page, passed to discover_pdf_urls.
    Return: None.
    """
    checker = RobotsChecker()
    allowed, reason = checker.check(config.domain)
    if not allowed:
        logger.error(f"[{name}] Compliance check failed ({reason}); refusing to crawl.")
        return
    logger.info(f"[{name}] Compliance check passed ({reason}).")

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    logger.info(f"[{name}] Discovering PDF links from {len(config.seed_pages)} seed page(s)...")
    pdf_links = discover_pdf_urls(config, session, max_secondary_pages=max_secondary_pages)
    logger.info(f"[{name}] Discovered {len(pdf_links)} candidate PDF URL(s).")

    if dry_run:
        for url, discovered_from in pdf_links[:20]:
            logger.info(f"  candidate: {url} (from {discovered_from})")
        if len(pdf_links) > 20:
            logger.info(f"  ... and {len(pdf_links) - 20} more")
        return

    out_dir = repo_root / config.language / "data" / "raw" / "manual" / "government_pdf"
    manifest_path = out_dir / "download_manifest.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    with open(manifest_path, "a", encoding="utf-8") as mf:
        for url, discovered_from in pdf_links:
            if limit and downloaded >= limit:
                logger.info(f"[{name}] Reached --limit ({limit}); stopping.")
                break
            time.sleep(config.crawl_delay)
            record = download_pdf(url, discovered_from, config, out_dir, session)
            if record is not None:
                mf.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
                downloaded += 1
                logger.info(f"[{name}] Downloaded {downloaded}: {record.local_path} ({record.bytes_written / 1e6:.2f} MB)")

    logger.info(f"[{name}] Finished: {downloaded} new PDF(s) downloaded.")


def main() -> None:
    """
    Purpose: CLI entry point -- runs an audit, a dry-run discovery, or a real
        download pass for one or more configured publishers.
    Parameters: None (arguments are read from sys.argv via argparse).
    Return: None.
    """
    parser = argparse.ArgumentParser(description="Discover and download PDFs from robots-compliant government sources.")
    parser.add_argument("--publisher", nargs="+", choices=list(PUBLISHERS.keys()), help="Publisher(s) to run; default is all configured publishers")
    parser.add_argument("--limit", type=int, default=None, help="Cap PDFs downloaded per publisher (useful for testing)")
    parser.add_argument("--dry-run", action="store_true", help="Discover and report candidate PDFs without downloading")
    parser.add_argument("--audit", action="store_true", help="Run only the robots.txt compliance check for every configured publisher")
    parser.add_argument("--max-secondary-pages", type=int, default=MAX_SECONDARY_PAGES, help=f"Cap on non-PDF links followed per seed page (default: {MAX_SECONDARY_PAGES})")
    args = parser.parse_args()

    repo_root = get_repo_root()

    if args.audit:
        run_audit(PUBLISHERS)
        return

    names = args.publisher or list(PUBLISHERS.keys())
    for name in names:
        collect_publisher(name, PUBLISHERS[name], repo_root, args.limit, args.dry_run, args.max_secondary_pages)


if __name__ == "__main__":
    main()
