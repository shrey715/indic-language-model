"""
publishers.py (scripts.collection.news)

Purpose: Configuration data shapes for the news-scraper source: which
publishers are configured, how each one's articles are discovered, and the
manual-corpus record shape scrape.py writes. Split out from the combined
scrape_manual.py so publisher configuration is reviewable independent of the
discovery/fetch/extract logic that consumes it.

Compliance: reuses scripts.collection.common.compliance's RobotsChecker and
AI_TRAINING_BOT_TOKENS -- same policy, checked live on every run, not
cached. Verified directly against real robots.txt files, not assumed
(2026-08-15): Navbharat Times declares "User-agent: meta-externalagent" /
"Disallow:/" -- a blanket block of a named AI-training bot -- and is
excluded on that basis. LiveHindustan declares "User-agent: Google-Extended"
/ "Allow: /" (explicitly allowed, not blocked) and passes. ABP Live Hindi,
OnlineKhabar, and Setopati all have clean wildcard-only robots.txt with no
AI-bot-specific rules at all. Ratopati is not configured here --
docs/directive_phase1.md flags its pagination discovery as unconfirmed, and
was not re-verified in this pass; a reasonable next addition once resolved.

ekantipur and annapurnapost (2026-08-16) are a different case worth flagging
explicitly: their robots.txt carries a "Content-Signal" preamble (a newer,
Cloudflare-originated convention citing EU DSM Directive Article 4 TDM
rights) explaining that an unset ai-train signal is neither a grant nor a
block -- but *is* an explicit reservation of the right to restrict later,
unlike a robots.txt that simply says nothing about AI use at all. Neither
site's robots.txt sets an actual ai-train value (confirmed: no
Content-Signal lines present at all, just the explanatory template) and
neither has a traditional Disallow rule blocking collection. Included here
on the user's explicit decision after this ambiguity was raised, not
because the signal was read as a clear "yes."

Known configuration pitfall, hit and fixed during testing: "ABP Live Hindi"
is NOT news.abplive.com -- that domain is ABP's English-language vertical
(confirmed the hard way: a real test run against it produced 229
rejections in a row, every single one at Devanagari ratio exactly 0.0,
before the cause was traced back to the wrong domain rather than a crawl
bug). The real Hindi site is www.abplive.com (title tag confirms: "Hindi
News, हिंदी न्यूज़ ... ABP News Hindi"), which is what PUBLISHERS now points
at. A reminder that a publisher name from an unverified source list is a
claim, not a fact, until the actual page content is checked.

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
    # Crawl-delay directive (a real protocol requirement, not a courtesy
    # default -- see scrape.py's MAX_FETCH_WORKERS docstring for why every
    # other publisher here uses bounded concurrency instead of a per-request
    # sleep). When True, scrape.py fetches this publisher single-threaded
    # with an actual crawl_delay-second sleep between requests rather than
    # the concurrent thread pool used elsewhere.
    respect_explicit_crawl_delay: bool = False


PUBLISHERS: Dict[str, NewsPublisherConfig] = {
    "prabhatkhabar": NewsPublisherConfig(
        name="prabhatkhabar",
        language="hindi",
        domain="www.prabhatkhabar.com",
        discovery_mode="sitemap",
        # robots.txt (2026-08-16): standard WP-content disallows only, no
        # AI-bot rules; article URLs (e.g. /state/bihar/patna/...) don't
        # match the site's "/*-story.html$" disallow rule, confirmed
        # against a real sitemap sample. Google News sitemap format (same
        # shape as ekantipur/mofa.gov.np). No sitemap index/REST API found
        # -- news-sitemap.xml alone (~700 URLs) is a rolling recent-content
        # window, same historical-depth constraint as livehindustan/
        # abplive_hindi below, not a deep archive like onlinekhabar's.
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
        # Category 1 = "English" (confirmed via /wp-json/wp/v2/categories) --
        # excluding it directly at discovery time, rather than relying only
        # on the post-fetch Devanagari-ratio filter, since a real deep-
        # pagination run showed an unfiltered feed spending the overwhelming
        # majority of fetch+extract time on English posts (918 candidates
        # processed for only 14 accepted before this fix).
        categories_exclude=[1],
    ),
    "setopati": NewsPublisherConfig(
        name="setopati",
        language="nepali",
        domain="www.setopati.com",
        discovery_mode="category_pagination",
        # Initial seed list (13 pages) was built from a stale/guessed
        # category set and exhausted its available pagination quickly (a
        # 2026-08-16 run finished at 6,463/8,697 candidates from those
        # alone). The real homepage nav (fetched directly, not guessed)
        # exposes a much larger set of actual content categories --
        # politics, sports, social, global, opinion, and literature notably
        # were missing entirely -- added below. Excluded: dashboard, login,
        # our-team, subscribe, unicode-converter (utility pages, not
        # content) and forex-rate/share-market (numeric rate tables, not
        # prose -- bullion is kept since it was already validated to work
        # in the original list).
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
        # robots.txt confirmed open but with an EXPLICIT Crawl-delay: 20
        # (2026-08-16) -- unlike every other publisher here, this is a real
        # protocol requirement, not a courtesy default, so
        # respect_explicit_crawl_delay=True forces scrape.py to fetch this
        # one single-threaded with an actual 20s sleep between requests
        # rather than the concurrent thread pool used elsewhere. Article
        # URLs are /story/{numeric_id}/{slug} -- a different shape than
        # setopati's {slug}/{slug}/{numeric_id}, which is why
        # ARTICLE_URL_PATTERN in discovery.py had to be widened to match
        # both (docs/directive_phase1.md originally flagged this
        # publisher's pagination discovery as unconfirmed; confirmed
        # working here).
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
        # robots.txt confirmed open (2026-08-16): "User-agent: * / Disallow:"
        # (blank Disallow = fully open), no AI-bot-specific rules. Standard
        # sitemap index with monthly + numbered sub-sitemaps -- same shape
        # discover_via_sitemap already handles for livehindustan/abplive_hindi.
        seed_pages=["https://nagariknews.nagariknetwork.com/sitemap.xml"],
        crawl_delay=2.0,
    ),
    "ekantipur": NewsPublisherConfig(
        name="ekantipur",
        language="nepali",
        domain="ekantipur.com",
        discovery_mode="sitemap",
        # /sitemap.xml itself is an HTML page on this site, not machine-
        # readable -- the real sitemap index lives at /sitemap_index (no
        # .xml extension), discovered via the <link rel="sitemap"> tag in
        # that HTML page's <head>. Its children are a mix of one
        # /sitemap_index/category sitemap (site navigation/listing pages,
        # not articles -- harmless noise discover_via_sitemap can't
        # distinguish from real content without over-fitting to this one
        # publisher, and downstream fetch_and_validate_article rejects
        # non-article pages the normal way) and ~500 dated
        # /sitemap_index/newsdetail/N sitemaps, apparently one per
        # day-ish batch (confirmed: newsdetail/1 was all 2026-08-16
        # articles). Google News sitemap extension
        # (<news:publication_date>), not <lastmod> -- see discovery.py's
        # date_tag fallback.
        # robots.txt (2026-08-16): explanatory Content-Signal preamble only
        # -- no User-agent/Disallow lines and no ai-train value actually
        # set (see this file's compliance note above and the user's
        # explicit go-ahead despite the ambiguity that preamble raises).
        seed_pages=["https://ekantipur.com/sitemap_index"],
        crawl_delay=2.0,
    ),
    "annapurnapost": NewsPublisherConfig(
        name="annapurnapost",
        language="nepali",
        domain="www.annapurnapost.com",
        discovery_mode="sitemap",
        # /sitemap.xml is a real sitemapindex, but its ~1,264 children are
        # paginated as "sitemap-news.xml?p=N" -- a query string after the
        # .xml extension, which discover_via_sitemap's old endswith(".xml")
        # check would have misclassified as a leaf URL instead of
        # recursing into it (fixed to key off the <sitemap>/<url> tag name
        # instead, per discovery.py). Page 1 (and the unparameterized base
        # URL) hold the newest articles by descending numeric ID.
        # robots.txt (2026-08-16): same Content-Signal preamble as
        # ekantipur, same caveat.
        seed_pages=["https://www.annapurnapost.com/sitemap.xml"],
        crawl_delay=2.0,
    ),
    "mofa_nepal": NewsPublisherConfig(
        name="mofa_nepal",
        language="nepali",
        domain="mofa.gov.np",
        discovery_mode="sitemap",
        # Same sitemap-index-with-query-string-paginated-children shape as
        # annapurnapost (see discover_via_sitemap's tag-name-based fix) --
        # only 10 pages total (small site, ~500 candidate URLs), formal
        # diplomatic/administrative-register press releases and monthly
        # reports, native HTML (trafilatura extraction, no PDF/OCR needed).
        # robots.txt (2026-08-16) declares an explicit "Crawl-delay: 10" --
        # a real protocol requirement, same treatment as ratopati.
        seed_pages=["https://mofa.gov.np/sitemap.xml"],
        crawl_delay=10.0,
        respect_explicit_crawl_delay=True,
    ),
    "mohfs_nepal": NewsPublisherConfig(
        name="mohfs_nepal",
        language="nepali",
        domain="mohfs.gov.np",
        discovery_mode="sitemap",
        # mohp.gov.np (Ministry of Health and Population) redirects here --
        # Ministry of Health and Family Services runs the same government
        # CMS/sitemap shape as mofa.gov.np (sitemap-news.xml?p=N, /content/
        # {id}/{slug}/ article URLs), so domain is mohfs.gov.np, not the
        # mohp.gov.np URL originally checked. Only 3 sitemap pages (small
        # site). robots.txt (2026-08-16) declares an explicit
        # "Crawl-delay: 10", same as mofa_nepal.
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
        # robots.txt confirmed open (2026-08-16): only /wp-admin/ disallowed,
        # no AI-bot-specific rules. WP REST API confirmed working and large
        # -- 259,955 posts total (x-wp-total header, full archive, no date
        # floor -- see scrape.py's PUBLISHED_AFTER), comparable in scale to
        # onlinekhabar's 461,833. No obvious English-language category found
        # in /wp-json/wp/v2/categories (unlike onlinekhabar's category 1),
        # so no categories_exclude is set here; the post-fetch
        # Devanagari-ratio filter is the only script-purity backstop, same
        # as every wp_rest_api publisher without a confirmed
        # foreign-language category.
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
