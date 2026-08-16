"""
downloader.py (scripts.collection.wikipedia)

Purpose: Dump acquisition and streaming for Wikipedia XML dumps -- mirror
resolution, parallel Range-request segmented download with resume support,
and incremental XML parsing. Split out from the combined
download_and_extract_wiki.py so the I/O-heavy download machinery is
independent of extraction/cleaning logic (wikitext_cleaner.py) and pipeline
orchestration (extract.py).

Design notes:
    - dumps.wikimedia.org actively 429s concurrent Range requests (confirmed
      by testing: 8 parallel connections triggered "429 Too Many Requests" on
      nearly every segment). The dumps.wikimedia.your.org mirror is meant for
      bulk/parallel access and tolerated 8 concurrent Range requests fine, so
      it's tried first via MIRROR_BASES; the primary is kept as a fallback
      for single-connection use.
    - download_dump() splits the file into parallel Range-request segments
      written via os.pwrite into a preallocated file, with per-segment
      progress persisted to a sidecar file so an interrupted download
      resumes instead of restarting.

Usage:
    from scripts.collection.wikipedia.downloader import download_dump, stream_wiki_articles
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import threading
import time
import xml.etree.ElementTree as ET
import bz2
import logging
from pathlib import Path
from typing import Dict, Generator, List, Tuple

import requests

from scripts.collection.common.compliance import USER_AGENT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("WikiDumpDownloader")

MIRROR_BASES = [
    "https://dumps.wikimedia.your.org",
    "https://dumps.wikimedia.org",
]

# Keyed by (language, project) so the same download machinery serves every
# Wikimedia sister project, not just Wikipedia itself -- extract.py's
# process_language() takes a project parameter for exactly this reason.
# Wikimedia's own dump-path convention is "{lang}{project}", e.g.
# "newiktionary" for Nepali Wiktionary (confirmed reachable 2026-08-16).
WIKI_DUMP_PATHS = {
    ("hindi", "wikipedia"): "hiwiki/latest/hiwiki-latest-pages-articles.xml.bz2",
    ("nepali", "wikipedia"): "newiki/latest/newiki-latest-pages-articles.xml.bz2",
    ("nepali", "wiktionary"): "newiktionary/latest/newiktionary-latest-pages-articles.xml.bz2",
    ("nepali", "wikibooks"): "newikibooks/latest/newikibooks-latest-pages-articles.xml.bz2",
}

DEFAULT_CONNECTIONS = 8
SEGMENT_CHUNK_SIZE = 256 * 1024
PROBE_TIMEOUT = 10
SEGMENT_MAX_RETRIES = 5


def resolve_dump_source(path_suffix: str, timeout: int = PROBE_TIMEOUT) -> Tuple[str, int, bool]:
    """
    Purpose: Find the first reachable mirror for a dump path and check
        whether it supports Range requests (needed for parallel segmented
        download).
    Parameters:
        path_suffix: Dump path relative to a mirror base, e.g. WIKI_DUMP_PATHS["nepali"].
        timeout: Per-mirror probe request timeout, in seconds.
    Return: (source_url, total_size_bytes, supports_range).
    """
    headers = {"User-Agent": USER_AGENT, "Range": "bytes=0-0"}
    for base in MIRROR_BASES:
        url = f"{base}/{path_suffix}"
        try:
            resp = requests.get(url, headers=headers, timeout=timeout, stream=True)
            if resp.status_code == 206 and "Content-Range" in resp.headers:
                total = int(resp.headers["Content-Range"].split("/")[-1])
                resp.close()
                logger.info(f"Source: {url} ({total / 1e6:.1f} MB, range-supported)")
                return url, total, True
            elif resp.status_code == 200:
                total = int(resp.headers.get("Content-Length", 0))
                resp.close()
                logger.info(f"Source: {url} ({total / 1e6:.1f} MB, no range support)")
                return url, total, False
            resp.close()
        except requests.RequestException as e:
            logger.warning(f"Source unreachable, trying next mirror: {url} ({e})")
            continue
    raise RuntimeError(f"No reachable mirror for {path_suffix} (tried {len(MIRROR_BASES)})")


def _compute_segments(total_size: int, n: int) -> List[Tuple[int, int]]:
    """
    Purpose: Divide a file into n contiguous byte-range segments of roughly equal size.
    Parameters:
        total_size: Total file size in bytes.
        n: Number of segments to divide into.
    Return: List of (start_byte, end_byte) tuples, inclusive on both ends, covering the whole file.
    """
    seg_size = total_size // n
    bounds = []
    for i in range(n):
        start = i * seg_size
        end = (start + seg_size - 1) if i < n - 1 else total_size - 1
        bounds.append((start, end))
    return bounds


def _download_segment(
    url: str,
    fd: int,
    start: int,
    end: int,
    seg_id: int,
    progress: Dict[int, int],
    lock: threading.Lock,
    retries: int = SEGMENT_MAX_RETRIES,
) -> None:
    """
    Purpose: Download one byte-range segment of a file via HTTP Range
        requests, writing directly into a preallocated file descriptor at
        the correct offset, resuming from progress[seg_id] if this segment
        was partially downloaded in an earlier run.
    Parameters:
        url: Source URL to download from.
        fd: Open file descriptor (O_RDWR) for the shared output file.
        start: Segment's first byte offset in the file.
        end: Segment's last byte offset in the file (inclusive).
        seg_id: Segment index, used as the key into progress.
        progress: Shared dict of {seg_id: bytes_downloaded_within_segment}, updated in place.
        lock: Lock guarding reads/writes to progress across worker threads.
        retries: Maximum retry attempts on request failure, with exponential backoff.
    Return: None. Raises RuntimeError if all retries are exhausted.
    """
    with lock:
        current_start = start + progress.get(seg_id, 0)
    if current_start > end:
        return

    for attempt in range(retries):
        try:
            headers = {"User-Agent": USER_AGENT, "Range": f"bytes={current_start}-{end}"}
            resp = requests.get(url, headers=headers, stream=True, timeout=(10, 30))
            resp.raise_for_status()
            offset = current_start
            for chunk in resp.iter_content(chunk_size=SEGMENT_CHUNK_SIZE):
                if not chunk:
                    continue
                os.pwrite(fd, chunk, offset)
                offset += len(chunk)
                with lock:
                    progress[seg_id] = offset - start
            return
        except requests.RequestException as e:
            wait = min(2 ** attempt, 20)
            logger.warning(f"Segment {seg_id} error ({e}); retry {attempt + 1}/{retries} in {wait}s")
            time.sleep(wait)
            with lock:
                current_start = start + progress.get(seg_id, 0)
    raise RuntimeError(f"Segment {seg_id} failed after {retries} retries")


def _download_sequential(url: str, temp_path: Path, total_size: int) -> None:
    """
    Purpose: Single-connection streaming download, used as a fallback when
        the source doesn't support Range requests.
    Parameters:
        url: Source URL to download from.
        temp_path: Path to write the download to.
        total_size: Expected total size in bytes (for progress reporting only; 0 if unknown).
    Return: None.
    """
    headers = {"User-Agent": USER_AGENT}
    response = requests.get(url, headers=headers, stream=True, timeout=(10, 30))
    response.raise_for_status()

    downloaded = 0
    start_time = time.time()
    with open(temp_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=SEGMENT_CHUNK_SIZE):
            if not chunk:
                continue
            f.write(chunk)
            downloaded += len(chunk)
            elapsed = time.time() - start_time
            if elapsed > 0:
                mb_done = downloaded / (1024 * 1024)
                mb_total = total_size / (1024 * 1024) if total_size > 0 else 0
                percent = (downloaded / total_size * 100) if total_size > 0 else 0
                speed = mb_done / elapsed
                sys.stdout.write(
                    f"\r  ... {mb_done:7.1f} MB / {mb_total:7.1f} MB ({percent:5.1f}%) @ {speed:5.2f} MB/s"
                )
                sys.stdout.flush()
    sys.stdout.write("\n")


def download_dump(path_suffix: str, output_path: Path, connections: int = DEFAULT_CONNECTIONS) -> None:
    """
    Purpose: Download a Wikipedia dump using parallel Range-request
        segments, with mirror fallback (resolve_dump_source), resume support
        via a progress sidecar file, and a single-connection fallback
        (_download_sequential) for sources without Range support.
    Parameters:
        path_suffix: Dump path relative to a mirror base, e.g. WIKI_DUMP_PATHS["nepali"].
        output_path: Final destination path for the completed download.
        connections: Number of parallel Range-request segments/threads.
    Return: None. Raises RuntimeError if the download doesn't complete.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(".tmp")
    progress_path = output_path.with_suffix(".progress.json")

    url, total_size, supports_range = resolve_dump_source(path_suffix)

    if not supports_range or total_size == 0:
        logger.info("Falling back to single-connection sequential download.")
        _download_sequential(url, temp_path, total_size)
        temp_path.replace(output_path)
        logger.info(f"Download completed: {output_path.stat().st_size / 1e6:.2f} MB on disk")
        return

    if not temp_path.exists() or temp_path.stat().st_size != total_size:
        with open(temp_path, "wb") as f:
            f.truncate(total_size)
        progress: Dict[int, int] = {}
    else:
        progress = {}
        if progress_path.exists():
            try:
                raw = json.loads(progress_path.read_text())
                if len(raw) == connections:
                    progress = {int(k): v for k, v in raw.items()}
            except Exception:
                progress = {}

    segment_bounds = _compute_segments(total_size, connections)
    lock = threading.Lock()
    fd = os.open(temp_path, os.O_RDWR)
    stop_flag = threading.Event()
    start_time = time.time()
    baseline = sum(progress.values())

    def reporter() -> None:
        """
        Purpose: Print aggregate download progress every 2 seconds until stop_flag is set.
        Parameters: None (closes over progress, lock, total_size, start_time, baseline, connections, stop_flag).
        Return: None.
        """
        while not stop_flag.wait(2):
            with lock:
                done = sum(progress.values())
            elapsed = time.time() - start_time
            speed = (done - baseline) / elapsed if elapsed > 0 else 0
            pct = done / total_size * 100
            sys.stdout.write(
                f"\r  ... {done / 1e6:7.1f} MB / {total_size / 1e6:7.1f} MB "
                f"({pct:5.1f}%) @ {speed / 1e6:5.2f} MB/s (x{connections} conns)"
            )
            sys.stdout.flush()

    reporter_thread = threading.Thread(target=reporter, daemon=True)
    reporter_thread.start()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=connections) as pool:
            futures = [
                pool.submit(_download_segment, url, fd, s, e, i, progress, lock)
                for i, (s, e) in enumerate(segment_bounds)
            ]
            for fut in concurrent.futures.as_completed(futures):
                fut.result()
                with lock:
                    progress_path.write_text(json.dumps(progress))
    finally:
        stop_flag.set()
        reporter_thread.join(timeout=3)
        os.close(fd)
        sys.stdout.write("\n")

    downloaded_total = sum(progress.values())
    if downloaded_total != total_size:
        raise RuntimeError(f"Download incomplete: {downloaded_total:,} / {total_size:,} bytes (rerun to resume)")

    temp_path.replace(output_path)
    progress_path.unlink(missing_ok=True)
    logger.info(f"Download completed: {output_path.stat().st_size / 1e6:.2f} MB on disk")


def stream_wiki_articles(dump_file: Path) -> Generator[Dict[str, str], None, None]:
    """
    Purpose: Incrementally stream raw title/text/timestamp for each
        mainspace, non-redirect page from a bz2-compressed XML dump, using
        iterparse so the whole dump never has to be held in memory.
    Parameters:
        dump_file: Path to the .xml.bz2 dump file.
    Return: Generator of {"title": str, "raw_text": str, "timestamp": str} dicts.
    """
    with bz2.open(dump_file, mode="rt", encoding="utf-8", errors="replace") as f:
        title = ""
        ns = ""
        text = ""
        timestamp = ""
        is_redirect = False

        for event, elem in ET.iterparse(f, events=("start", "end")):
            tag = elem.tag.split("}")[-1]

            if event == "start" and tag == "redirect":
                is_redirect = True

            if event == "end":
                if tag == "title":
                    title = elem.text or ""
                elif tag == "ns":
                    ns = elem.text or ""
                elif tag == "timestamp":
                    timestamp = elem.text or ""
                elif tag == "text":
                    text = elem.text or ""
                elif tag == "page":
                    if ns == "0" and not is_redirect and text:
                        yield {
                            "title": title.strip(),
                            "raw_text": text,
                            "timestamp": timestamp.strip(),
                        }
                    title = ""
                    ns = ""
                    text = ""
                    timestamp = ""
                    is_redirect = False
                    elem.clear()
