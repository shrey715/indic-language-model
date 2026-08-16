"""
discovery.py (scripts.collection.news)

Purpose: Article-URL discovery mechanisms for the news scraper -- recursive
sitemap crawl, WordPress REST API, and category-page pagination -- one
function per NewsPublisherConfig.discovery_mode. Split out from the combined
scrape_manual.py so discovery (no article fetching/extraction) is testable
independent of the fetch/extract/validate pipeline in scrape.py.

Usage:
    from scripts.collection.news.discovery import discover_via_sitemap, discover_via_wp_rest_api, discover_via_category_pagination
"""

from __future__ import annotations

import concurrent.futures
import logging
import re
import time
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple

import requests
from bs4 import BeautifulSoup

from scripts.collection.news.publishers import NewsPublisherConfig

logger = logging.getLogger("ManualScraper")

REQUEST_TIMEOUT = 15
MAX_SITEMAP_DEPTH = 3
# Applies uniformly at every recursion depth (sitemap-index entries AND
# leaf-sitemap article entries alike). Confirmed too low at 20: one real
# ABP Live daily sub-sitemap had 338 <url> entries, so the old default was
# silently discarding ~94% of each day's articles before they were even
# considered.
MAX_SITEMAP_CHILDREN = 150
MAX_PAGES_PER_CATEGORY = 3

# Matches an article URL with a numeric ID somewhere in the path, either at
# the end (e.g. Setopati: https://www.setopati.com/cover-story/the-wheels/395681)
# or in the middle followed by a slug (e.g. Ratopati:
# https://www.ratopati.com/story/584814/locals-benefit-from-arjuni-snakebite-treatment-center)
# -- distinguishes real articles from category/tag/author listing pages on
# sites whose sitemap only exposes taxonomy pages (see Setopati below: its
# sitemap.xml lists category.xml/pages.xml/authors.xml/tags.xml/members.xml,
# none of which are actual article listings, confirmed by fetching them
# directly). Started as end-anchored-only ("...(?:/slug)?/\d+/?$"); widened
# once Ratopati's number-then-slug URL shape didn't match it at all.
ARTICLE_URL_PATTERN = re.compile(r"^https?://[^/]+/(?:[a-z0-9-]+/)*\d+(?:/[a-z0-9-]+)?/?$", re.IGNORECASE)


def discover_via_sitemap(
    config: NewsPublisherConfig,
    session: requests.Session,
    max_depth: int = MAX_SITEMAP_DEPTH,
    max_children: int = MAX_SITEMAP_CHILDREN,
) -> List[Tuple[str, Optional[str]]]:
    """
    Purpose: Recursively crawl a publisher's sitemap tree (handles both
        direct article sitemaps and multi-level sitemap indexes, e.g. an
        index of daily sub-sitemaps or an index of category sitemaps),
        collecting non-sitemap <loc> entries as article candidates along
        with their <lastmod> where declared.
    Parameters:
        config: NewsPublisherConfig to discover articles for.
        session: Shared requests.Session.
        max_depth: Maximum sitemap-index nesting depth to follow.
        max_children: Cap on sub-sitemaps followed per level, to bound crawl time.
    Return: List of (article_url, lastmod_or_None) tuples, deduplicated by article_url.
    """
    seen: Dict[str, Optional[str]] = {}

    def _crawl(url: str, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
        except requests.RequestException as e:
            logger.warning(f"[{config.name}] Could not fetch sitemap {url}: {e}")
            return

        soup = BeautifulSoup(resp.content, "xml")
        entries = soup.find_all(["url", "sitemap"])
        children = []
        for entry in entries[:max_children]:
            loc_tag = entry.find("loc")
            if loc_tag is None or not loc_tag.text:
                continue
            loc = loc_tag.text.strip()
            # <lastmod> is the standard sitemap-protocol date tag; some
            # publishers (e.g. ekantipur) use the Google News sitemap
            # extension instead, which carries the date as
            # <news:publication_date> -- BeautifulSoup's xml parser strips
            # namespace prefixes, so this is just "publication_date" once
            # parsed. Checked for only as a fallback since <lastmod> is more
            # common and should win where both are present.
            date_tag = entry.find("lastmod") or entry.find("publication_date")
            date_hint = date_tag.text.strip() if date_tag is not None else None
            # A <sitemap> element (sitemapindex entry) always means "more
            # sitemap to recurse into"; a <url> element (urlset entry)
            # always means "leaf content page" -- this is true regardless
            # of the loc URL's own shape. Previously decided by whether loc
            # ended in ".xml", which broke on real publishers: annapurnapost
            # paginates sub-sitemaps as "sitemap-news.xml?p=2" (query
            # string after the extension, so it doesn't end in ".xml") and
            # ekantipur's sub-sitemaps have no extension at all
            # ("/sitemap_index/newsdetail/1"). The tag name is what the
            # sitemap protocol itself uses to make this distinction, so
            # trusting it directly is both correct and simpler.
            if entry.name == "sitemap":
                children.append(loc)
            else:
                seen.setdefault(loc, date_hint)

        for child in children:
            time.sleep(config.crawl_delay)
            _crawl(child, depth + 1)

    for seed in config.seed_pages:
        _crawl(seed, 0)

    return list(seen.items())


def discover_via_category_pagination(
    config: NewsPublisherConfig,
    session: requests.Session,
    max_pages_per_category: int = MAX_PAGES_PER_CATEGORY,
) -> List[Tuple[str, Optional[str]]]:
    """
    Purpose: Crawl each configured category listing page (and its
        "?page=N" pagination) collecting links that match ARTICLE_URL_PATTERN,
        for publishers whose sitemap doesn't expose individual articles.
    Parameters:
        config: NewsPublisherConfig to discover articles for (seed_pages are category listing URLs).
        session: Shared requests.Session.
        max_pages_per_category: Maximum paginated pages fetched per category.
    Return: List of (article_url, None) tuples -- no date hint is available
        from a listing page, so published_at relies entirely on trafilatura's
        extraction for this discovery mode.
    """
    seen: Dict[str, Optional[str]] = {}

    # Discovery must fully finish before scrape_publisher() starts writing
    # anything, and a category list can now run to hundreds of pages each
    # (see discover_via_wp_rest_api's matching progress log for why this
    # matters -- same silent-for-a-long-time risk applies here).
    for category_index, category_url in enumerate(config.seed_pages, start=1):
        logger.info(f"[{config.name}] discovery: category {category_index}/{len(config.seed_pages)} ({category_url}), {len(seen):,} article(s) found so far")
        for page in range(1, max_pages_per_category + 1):
            page_url = category_url if page == 1 else f"{category_url}?page={page}"
            try:
                resp = session.get(page_url, timeout=REQUEST_TIMEOUT)
                resp.raise_for_status()
            except requests.RequestException as e:
                logger.warning(f"[{config.name}] Could not fetch category page {page_url}: {e}")
                break

            resp.encoding = resp.apparent_encoding
            soup = BeautifulSoup(resp.text, "lxml")
            links = [urllib.parse.urljoin(page_url, a.get("href", "")) for a in soup.find_all("a", href=True)]
            found_new = False
            for link in links:
                if urllib.parse.urlparse(link).netloc != config.domain:
                    continue
                if ARTICLE_URL_PATTERN.match(link) and link not in seen:
                    seen[link] = None
                    found_new = True

            if not found_new:
                break
            time.sleep(config.crawl_delay)

    return list(seen.items())


def _fetch_wp_page(
    config: NewsPublisherConfig,
    session: requests.Session,
    cutoff_date: Optional[str],
    per_page: int,
    page: int,
    before_date: Optional[str] = None,
) -> Optional[List[dict]]:
    """
    Purpose: Fetch one page of a WordPress REST API post listing. Split out
        from discover_via_wp_rest_api so pages can be fetched concurrently
        (see that function's docstring for why).
    Parameters:
        config: NewsPublisherConfig to fetch for (must set api_base).
        session: Shared requests.Session.
        cutoff_date: "YYYY-MM-DD" floor passed to the API's `after`
            parameter, or None to fetch the full archive with no
            server-side date filter.
        per_page: Articles requested per page.
        page: 1-indexed page number to fetch.
        before_date: "YYYY-MM-DD" ceiling passed to the API's `before`
            parameter, or None for no upper bound. Combined with
            cutoff_date, this carves out one date window -- see
            discover_via_wp_rest_api's docstring for why (running several
            concurrent, date-disjoint scrapes against the same publisher).
    Return: List of post dicts (possibly empty, meaning no more pages exist), or None on fetch/parse failure.
    """
    params: Dict[str, Any] = {"per_page": per_page, "page": page}
    if cutoff_date:
        params["after"] = f"{cutoff_date}T00:00:00"
    if before_date:
        params["before"] = f"{before_date}T23:59:59"
    if config.categories_exclude:
        params["categories_exclude"] = ",".join(str(c) for c in config.categories_exclude)
    try:
        resp = session.get(config.api_base, params=params, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as e:
        logger.warning(f"[{config.name}] WP REST API request failed on page {page}: {e}")
        return None
    if resp.status_code != 200:
        return None
    try:
        return resp.json()
    except ValueError:
        return None


def discover_via_wp_rest_api(
    config: NewsPublisherConfig,
    session: requests.Session,
    cutoff_date: Optional[str],
    max_pages: int = 5,
    per_page: int = 20,
    max_workers: int = 8,
    before_date: Optional[str] = None,
) -> List[Tuple[str, Optional[str]]]:
    """
    Purpose: Discover article URLs via a WordPress REST API, optionally
        server-side filtered by publish date -- the most reliable discovery
        method available (no sitemap-lag or HTML-parsing guesswork). Fetches
        pages max_workers-at-a-time via a thread pool rather than one page
        at a time -- confirmed necessary on real sources: onlinekhabar alone
        has 461,833 posts total (23,092 pages at per_page=20), and
        sequential single-page requests at a 1s crawl_delay would take
        many hours of discovery before a single article gets fetched, with
        no partial-discovery resumability if interrupted (see the progress
        log below, added for exactly this reason). Concurrency is safe here
        for the same reason it was for the archive.org collector: this is
        I/O-bound waiting on API latency, and a handful of concurrent
        connections to a production WordPress site is modest, not abusive.
    Parameters:
        config: NewsPublisherConfig to discover articles for (must set api_base).
        session: Shared requests.Session.
        cutoff_date: "YYYY-MM-DD" floor passed to the API's `after`
            parameter, or None to walk the full archive with no
            server-side date filter (discovery stops on the site's own
            pagination end, same as any other value).
        max_pages: Maximum result pages to fetch.
        per_page: Articles requested per page.
        max_workers: Number of pages fetched concurrently per batch.
        before_date: "YYYY-MM-DD" ceiling passed to the API's `before`
            parameter, or None for no upper bound. Set alongside cutoff_date
            to carve out one date window -- see scrape.py's --after-date/
            --before-date flags, which let several scrape_publisher() runs
            against the SAME publisher cover disjoint chronological slices
            concurrently (each with its own output/state files -- see
            scrape_publisher's docstring) instead of one process walking
            the whole archive newest-to-oldest alone.
    Return: List of (article_url, published_date) tuples.
    """
    articles: List[Tuple[str, Optional[str]]] = []
    page = 1
    # Discovery must fully finish before scrape_publisher() starts writing
    # anything (no partial-discovery checkpointing), and a full-archive
    # max_pages can now run into the tens of thousands -- without a
    # progress log this stage is otherwise silent for however long that
    # takes, indistinguishable from a hang. Logged every ~20 batches rather
    # than every batch to avoid flooding the log at max_workers=8 (every
    # ~160 pages).
    batches_done = 0
    while page <= max_pages:
        batch = list(range(page, min(page + max_workers, max_pages + 1)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_fetch_wp_page, config, session, cutoff_date, per_page, p, before_date): p for p in batch}
            results = {futures[f]: f.result() for f in concurrent.futures.as_completed(futures)}

        reached_end = False
        for p in sorted(results):
            posts = results[p]
            if not posts:
                reached_end = True
                break
            for post in posts:
                link = post.get("link")
                date = post.get("date")
                if link:
                    articles.append((link, date))
        if reached_end:
            break
        page += max_workers
        batches_done += 1
        if batches_done % 20 == 0:
            logger.info(f"[{config.name}] discovery: page {page}/{max_pages}, {len(articles):,} article(s) found so far")
    return articles
