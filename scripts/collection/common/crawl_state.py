"""
crawl_state.py (scripts.collection.common)

Purpose: Shared per-source visited-item checkpoint, so a crawl/collection
run can pause and resume across sessions without re-fetching already-seen
items. Originally defined inside scripts/collection/news/scrape.py; pulled
out here once a second collector (scripts/collection/archive_org/) needed
the identical mechanism -- a genuinely shared cross-cutting concern, not
owned by news scraping specifically.

Usage:
    from scripts.collection.common.crawl_state import CrawlState
    state = CrawlState(checkpoint_path)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Set


class CrawlState:
    """
    Purpose: Per-source visited-item checkpoint (a URL, an archive.org
        identifier, etc.), so a crawl can pause and resume across sessions
        without re-fetching already-seen items.
    Parameters: N/A (class; see __init__).
    Return: N/A.
    """

    def __init__(self, path: Path):
        """
        Purpose: Load a visited-item set from disk, if present.
        Parameters:
            path: Path to this source's checkpoint file.
        Return: None.
        """
        self.path = path
        self.visited: Set[str] = set()
        if path.exists():
            try:
                self.visited = set(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                self.visited = set()

    def has_visited(self, key: str) -> bool:
        """
        Purpose: Check whether an item was already processed in a prior run.
        Parameters:
            key: Item identifier to check (a URL, an archive.org identifier, ...).
        Return: True if already visited.
        """
        return key in self.visited

    def mark_visited(self, key: str) -> None:
        """
        Purpose: Record an item as processed (accepted or rejected either way -- both outcomes are final).
        Parameters:
            key: Item identifier to mark.
        Return: None.
        """
        self.visited.add(key)

    def save(self) -> None:
        """
        Purpose: Persist the visited-item set back to disk.
        Parameters: None.
        Return: None.
        """
        self.path.write_text(json.dumps(sorted(self.visited), ensure_ascii=False), encoding="utf-8")
