"""
compliance.py

Purpose: Shared crawl-compliance policy for every collection source that
fetches from the live web (news/scrape.py, archive_org/collect.py,
wikipedia/downloader.py) -- live robots.txt checking plus the project's
named-AI-training-bot exclusion policy (docs/directive_phase1.md section 3).
Originally lived inside a since-removed government-PDF collector and was
imported sideways from the news scraper; pulled out here since it's a
genuinely shared cross-cutting concern owned by no single source.

Policy: a domain is only compliant to crawl if (a) its robots.txt is
reachable, (b) this crawler's own User-Agent is not disallowed from "/", and
(c) no named AI-training-bot token (AI_TRAINING_BOT_TOKENS) is
blanket-disallowed with "Disallow: /" -- checked and enforced even though
this crawler doesn't identify as one of those tokens itself, since a
publisher blocking named AI bots is a clear policy signal regardless of
literal User-Agent string matching. Re-verified live on every run rather
than trusting a cached/hardcoded assumption.

Usage:
    from scripts.collection.common.compliance import RobotsChecker, USER_AGENT
    checker = RobotsChecker()
    allowed, reason = checker.check("www.example.gov.np")
"""

from __future__ import annotations

import urllib.robotparser
from typing import Dict, List, Optional, Tuple

import requests

USER_AGENT = "IndicLanguageModelPretraining/1.0 (academic research; contact: student@research.ac.in)"
REQUEST_TIMEOUT = 15

# Named AI-training-bot user-agent tokens. A publisher that blanket-disallows
# any of these fails compliance even though this crawler doesn't identify as
# one of them -- treating a named AI-bot block as a clear "no" regardless of
# literal UA-string matching is a deliberate design decision from
# docs/directive_phase1.md section 3, not just conservatism.
AI_TRAINING_BOT_TOKENS = [
    "GPTBot", "ChatGPT-User", "CCBot", "Google-Extended", "ClaudeBot",
    "anthropic-ai", "Claude-Web", "Applebot-Extended", "Bytespider",
    "Meta-ExternalAgent", "Meta-ExternalFetcher", "Diffbot", "PerplexityBot",
    "cohere-ai", "Omgili", "FacebookBot",
]


def _parse_robots_blocks(robots_text: str) -> Dict[str, List[str]]:
    """
    Purpose: Group a robots.txt file's Disallow rules by the user-agent
        block(s) they belong to (case-insensitive on the "User-agent"/
        "Disallow" directive names, case-preserving on the token/path
        values). Handles multiple User-agent lines sharing one Disallow
        block -- a common real robots.txt pattern (e.g. several named AI
        crawlers listed together before one shared "Disallow: /") -- by
        accumulating consecutive User-agent lines into the current group and
        only starting a new group once a non-User-agent directive has been
        seen for it. An earlier version reset to a single-agent group on
        every User-agent line regardless of grouping, which silently
        dropped Disallow rules for every agent but the last one listed in a
        group -- confirmed on a synthetic case matching real robots.txt
        structure ("User-agent: GPTBot" / "User-agent: CCBot" / "Disallow:
        /"): GPTBot came back with no recorded rules at all, which would
        have made RobotsChecker.check() wrongly conclude a site allowed a
        named AI-training bot it had explicitly blocked.
    Parameters:
        robots_text: Raw robots.txt file contents.
    Return: Dict of {user_agent_token: [disallow_path, ...]}.
    """
    blocks: Dict[str, List[str]] = {}
    current_agents: List[str] = []
    accepting_new_agents = True
    for raw_line in robots_text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        directive, _, value = line.partition(":")
        directive = directive.strip().lower()
        value = value.strip()
        if directive == "user-agent":
            if not accepting_new_agents:
                current_agents = []
                accepting_new_agents = True
            current_agents.append(value)
            blocks.setdefault(value, [])
        else:
            accepting_new_agents = False
            if directive == "disallow":
                for agent in current_agents:
                    blocks[agent].append(value)
    return blocks


class RobotsChecker:
    """
    Purpose: Live robots.txt compliance check for one domain at a time,
        enforcing both the crawler's own User-Agent allowance and the
        named-AI-bot-token exclusion policy (see AI_TRAINING_BOT_TOKENS).
    Parameters: N/A (class; see __init__).
    Return: N/A.
    """

    def __init__(self, user_agent: str = USER_AGENT):
        """
        Purpose: Configure a checker with a per-domain robots.txt cache.
        Parameters:
            user_agent: User-Agent string this crawler identifies as.
        Return: None.
        """
        self.user_agent = user_agent
        self._cache: Dict[str, Optional[str]] = {}

    def _fetch_robots_txt(self, domain: str) -> Optional[str]:
        """
        Purpose: Fetch and cache one domain's robots.txt.
        Parameters:
            domain: Bare domain (no scheme), e.g. "www.nrb.org.np".
        Return: robots.txt body, or None if unreachable / non-200.
        """
        if domain in self._cache:
            return self._cache[domain]
        try:
            resp = requests.get(
                f"https://{domain}/robots.txt", headers={"User-Agent": self.user_agent}, timeout=REQUEST_TIMEOUT
            )
            text = resp.text if resp.status_code == 200 else None
        except requests.RequestException:
            text = None
        self._cache[domain] = text
        return text

    def check(self, domain: str) -> Tuple[bool, str]:
        """
        Purpose: Check whether a domain is compliant to crawl -- reachable
            robots.txt, this crawler's User-Agent not disallowed from "/",
            and no named AI-training bot token blanket-disallowed.
        Parameters:
            domain: Bare domain (no scheme), e.g. "www.nrb.org.np".
        Return: (allowed, reason).
        """
        robots_text = self._fetch_robots_txt(domain)
        if robots_text is None:
            return False, "robots_txt_unreachable_or_missing"

        blocks = _parse_robots_blocks(robots_text)
        for token in AI_TRAINING_BOT_TOKENS:
            for agent, disallows in blocks.items():
                if agent.lower() == token.lower() and any(d.strip() == "/" for d in disallows):
                    return False, f"blocks_ai_training_bot:{token}"

        rp = urllib.robotparser.RobotFileParser()
        rp.parse(robots_text.splitlines())
        if not rp.can_fetch(self.user_agent, f"https://{domain}/"):
            return False, "disallowed_for_our_user_agent"

        return True, "ok"
