"""
publishers.py (scripts.collection.news)

Purpose: Configuration data shapes for the news-scraper source: which
publishers are configured, how each one's articles are discovered, and the
manual-corpus record shape scrape.py writes. Split out from the combined
scrape_manual.py so publisher configuration is reviewable independent of the
discovery/fetch/extract logic that consumes it.

Compliance: reuses scripts.collection.common.compliance's RobotsChecker and
AI_TRAINING_BOT_TOKENS -- same policy, checked live on every run, not
cached. Navbharat Times is excluded: its robots.txt blocks the
meta-externalagent AI-training bot. LiveHindustan explicitly allows
Google-Extended. ABP Live Hindi, OnlineKhabar, and Setopati have no
AI-bot-specific robots.txt rules. Ratopati is not configured here; its
pagination discovery is unconfirmed.

ekantipur and annapurnapost's robots.txt carries a "Content-Signal"
preamble (a Cloudflare-originated convention citing EU DSM Directive
Article 4 TDM rights) reserving the right to restrict AI use later,
without currently setting an actual ai-train value or a Disallow rule.
Included here on the user's explicit decision despite that ambiguity.

Configuration note: "ABP Live Hindi" is www.abplive.com, not
news.abplive.com (ABP's English-language vertical) -- confirmed via the
site's title tag ("Hindi News, हिंदी न्यूज़ ... ABP News Hindi").

Usage:
    from scripts.collection.news.publishers import PUBLISHERS, NewsPublisherConfig, ScrapeRecord
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class NewsPublisherConfig:
    """
    Purpose: One news-site source -- domain, discovery mechanism, and crawl
        politeness/cleanup settings.
    Parameters: N/A (dataclass; fields below double as constructor args).
    Return: N/A.
    """

    name: str
    language: str
    domain: str
    discovery_mode: str  # "sitemap" | "wp_rest_api" | "category_pagination"
    seed_pages: List[str] = field(default_factory=list)
    api_base: Optional[str] = None
    crawl_delay: float = 2.0
    strip_ai_summary: bool = False
    categories_exclude: List[int] = field(default_factory=list)  # wp_rest_api mode only
    # True only for publishers whose robots.txt declares an explicit
    # Crawl-delay directive. When True, scrape.py fetches this publisher
    # single-threaded with an actual crawl_delay-second sleep between
    # requests instead of the concurrent thread pool used elsewhere.
    respect_explicit_crawl_delay: bool = False


PUBLISHERS: Dict[str, NewsPublisherConfig] = {
    "prabhatkhabar": NewsPublisherConfig(
        name="prabhatkhabar",
        language="hindi",
        domain="www.prabhatkhabar.com",
        discovery_mode="sitemap",
        # Google News sitemap format; news-sitemap.xml is a rolling
        # recent-content window, not a deep archive.
        seed_pages=["https://www.prabhatkhabar.com/news-sitemap.xml"],
        crawl_delay=2.0,
    ),
    "livehindustan": NewsPublisherConfig(
        name="livehindustan",
        language="hindi",
        domain="www.livehindustan.com",
        discovery_mode="sitemap",
        seed_pages=["https://www.livehindustan.com/news-sitemap.xml"],
        crawl_delay=2.0,
    ),
    "abplive_hindi": NewsPublisherConfig(
        name="abplive_hindi",
        language="hindi",
        domain="www.abplive.com",
        discovery_mode="sitemap",
        seed_pages=["https://www.abplive.com/news-sitemap.xml"],
        crawl_delay=2.0,
    ),
    "onlinekhabar": NewsPublisherConfig(
        name="onlinekhabar",
        language="nepali",
        domain="www.onlinekhabar.com",
        discovery_mode="wp_rest_api",
        api_base="https://www.onlinekhabar.com/wp-json/wp/v2/posts",
        crawl_delay=1.0,
        strip_ai_summary=True,
        # Category 1 = "English" -- excluded at discovery time rather than
        # relying only on the post-fetch Devanagari-ratio filter, since an
        # unfiltered feed spends most of its fetch+extract time on English posts.
        categories_exclude=[1],
    ),
    "setopati": NewsPublisherConfig(
        name="setopati",
        language="nepali",
        domain="www.setopati.com",
        discovery_mode="category_pagination",
        # Category list sourced from the live homepage nav. Excludes
        # dashboard/login/our-team/subscribe/unicode-converter (utility
        # pages, not content) and forex-rate/share-market (numeric rate
        # tables, not prose).
        seed_pages=[
            "https://www.setopati.com/cover-story",
            "https://www.setopati.com/special-story",
            "https://www.setopati.com/we-people",
            "https://www.setopati.com/sanskriti",
            "https://www.setopati.com/setopati-debate",
            "https://www.setopati.com/art",
            "https://www.setopati.com/blog",
            "https://www.setopati.com/bullion",
            "https://www.setopati.com/question-answer",
            "https://www.setopati.com/fintech-setopati",
            "https://www.setopati.com/genzmartyrs",
            "https://www.setopati.com/reform-agenda",
            "https://www.setopati.com/katha-ye",
            "https://www.setopati.com/politics",
            "https://www.setopati.com/sports",
            "https://www.setopati.com/social",
            "https://www.setopati.com/global",
            "https://www.setopati.com/opinion",
            "https://www.setopati.com/literature",
            "https://www.setopati.com/exclusive",
            "https://www.setopati.com/nepali-brand",
            "https://www.setopati.com/keta-keti-kura",
            "https://www.setopati.com/kinmel",
            "https://www.setopati.com/ghumphir",
            "https://www.setopati.com/readers-opinion",
            "https://www.setopati.com/the-wheels",
        ],
        crawl_delay=2.0,
    ),
    "ratopati": NewsPublisherConfig(
        name="ratopati",
        language="nepali",
        domain="www.ratopati.com",
        discovery_mode="category_pagination",
        # robots.txt declares an explicit Crawl-delay: 20, a real protocol
        # requirement, so respect_explicit_crawl_delay=True fetches this
        # publisher single-threaded with an actual sleep between requests
        # rather than the concurrent pool used elsewhere. Article URLs are
        # /story/{id}/{slug}, a different shape than setopati's
        # {slug}/{slug}/{id} -- ARTICLE_URL_PATTERN in discovery.py matches both.
        seed_pages=[
            "https://www.ratopati.com/category/news",
            "https://www.ratopati.com/category/politics",
            "https://www.ratopati.com/category/international",
            "https://www.ratopati.com/category/economy",
            "https://www.ratopati.com/category/sport",
            "https://www.ratopati.com/category/literature",
            "https://www.ratopati.com/category/interview",
            "https://www.ratopati.com/category/blog",
            "https://www.ratopati.com/category/crime",
            "https://www.ratopati.com/category/education",
            "https://www.ratopati.com/category/court-office",
        ],
        crawl_delay=20.0,
        respect_explicit_crawl_delay=True,
    ),
    "nagariknews": NewsPublisherConfig(
        name="nagariknews",
        language="nepali",
        domain="nagariknews.nagariknetwork.com",
        discovery_mode="sitemap",
        # Standard sitemap index with monthly + numbered sub-sitemaps.
        seed_pages=["https://nagariknews.nagariknetwork.com/sitemap.xml"],
        crawl_delay=2.0,
    ),
    "ekantipur": NewsPublisherConfig(
        name="ekantipur",
        language="nepali",
        domain="ekantipur.com",
        discovery_mode="sitemap",
        # /sitemap.xml is an HTML page here, not machine-readable -- the
        # real sitemap index is at /sitemap_index, discovered via the
        # <link rel="sitemap"> tag in that page's <head>. Children include
        # a category-listing sitemap (non-article pages, rejected normally
        # downstream by fetch_and_validate_article) and dated
        # /sitemap_index/newsdetail/N sitemaps. Uses the Google News
        # sitemap extension (<news:publication_date>), not <lastmod> --
        # see discovery.py's date_tag fallback.
        seed_pages=["https://ekantipur.com/sitemap_index"],
        crawl_delay=2.0,
    ),
    "annapurnapost": NewsPublisherConfig(
        name="annapurnapost",
        language="nepali",
        domain="www.annapurnapost.com",
        discovery_mode="sitemap",
        # /sitemap.xml is a sitemapindex whose children are paginated as
        # "sitemap-news.xml?p=N" -- a query string after the .xml
        # extension, so discover_via_sitemap keys off the <sitemap>/<url>
        # tag name rather than an endswith(".xml") check. Page 1 (and the
        # unparameterized base URL) hold the newest articles.
        seed_pages=["https://www.annapurnapost.com/sitemap.xml"],
        crawl_delay=2.0,
    ),
    "mofa_nepal": NewsPublisherConfig(
        name="mofa_nepal",
        language="nepali",
        domain="mofa.gov.np",
        discovery_mode="sitemap",
        # Same query-string-paginated sitemap shape as annapurnapost.
        # Formal diplomatic press releases and monthly reports, native
        # HTML. robots.txt declares an explicit Crawl-delay: 10.
        seed_pages=["https://mofa.gov.np/sitemap.xml"],
        crawl_delay=10.0,
        respect_explicit_crawl_delay=True,
    ),
    "mohfs_nepal": NewsPublisherConfig(
        name="mohfs_nepal",
        language="nepali",
        domain="mohfs.gov.np",
        discovery_mode="sitemap",
        # mohp.gov.np (Ministry of Health and Population) redirects to
        # mohfs.gov.np, which runs the same government CMS/sitemap shape
        # as mofa.gov.np. robots.txt declares Crawl-delay: 10.
        seed_pages=["https://mohfs.gov.np/sitemap.xml"],
        crawl_delay=10.0,
        respect_explicit_crawl_delay=True,
    ),
    "khabarhub": NewsPublisherConfig(
        name="khabarhub",
        language="nepali",
        domain="khabarhub.com",
        discovery_mode="wp_rest_api",
        api_base="https://khabarhub.com/wp-json/wp/v2/posts",
        crawl_delay=1.0,
        # No English-language category found in /wp-json/wp/v2/categories
        # (unlike onlinekhabar's category 1), so no categories_exclude is
        # set; the post-fetch Devanagari-ratio filter is the only
        # script-purity backstop.
    ),
}


@dataclass
class ScrapeRecord:
    """
    Purpose: One accepted news article, in the manual-corpus record shape
        every other source uses.
    Parameters: N/A (dataclass; fields below double as constructor args).
    Return: N/A.
    """

    text: str
    url: str
    publisher: str
    published_at: str
    fetched_at: str
    language: str
    word_count: int
    collection_method: str = "self_written_news_crawler"
