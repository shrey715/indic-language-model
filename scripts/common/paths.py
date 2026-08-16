"""
paths.py

Purpose: Single source of truth for resolving the repository root, shared
across every collection and processing module -- lives directly under
scripts/ (not nested inside collection/ or processing/) since both depend on
it and neither should depend on the other. Previously duplicated verbatim
(as a `Path(__file__).resolve().parent.parent.parent` one-liner) in every
single script in this project; centralizing it here means a future
directory-depth change (like the one that introduced this module) only needs
fixing in one place, and it's now depth-independent besides.

Usage:
    from scripts.common.paths import get_repo_root
    repo_root = get_repo_root()
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT_MARKER = "pyproject.toml"


def get_repo_root() -> Path:
    """
    Purpose: Resolve the repository root by walking up from this file's
        location until a directory containing REPO_ROOT_MARKER is found.
        Depth-independent (unlike a hardcoded chain of .parent calls), so
        modules at any nesting depth under scripts/ resolve the same root.
    Parameters: None.
    Return: Path to the repository root.
    """
    candidate = Path(__file__).resolve().parent
    while not (candidate / REPO_ROOT_MARKER).exists():
        if candidate.parent == candidate:
            raise RuntimeError(
                f"Could not find repository root (no {REPO_ROOT_MARKER} found in any parent of {Path(__file__).resolve()})"
            )
        candidate = candidate.parent
    return candidate


def bootstrap_repo_root_on_syspath(this_file: str) -> Path:
    """
    Purpose: Entry-point bootstrap -- find and return the repository root,
        inserting it onto sys.path so absolute imports like
        `from scripts.processing.common.records import Record` work
        regardless of which directory a script is invoked from. Only needed
        by scripts meant to be *run directly* (their __main__ block); a
        module that's only ever imported doesn't need this, since whatever
        imported it already put the repo root on sys.path first. Deliberately
        does not import get_repo_root() from this same module -- a script
        being bootstrapped can't yet import anything under scripts/, since
        that's precisely the problem this function solves -- so the
        directory walk is duplicated inline instead.
    Parameters:
        this_file: The caller's __file__.
    Return: Path to the repository root (already inserted at sys.path[0]).
    """
    import sys

    candidate = Path(this_file).resolve().parent
    while not (candidate / REPO_ROOT_MARKER).exists():
        if candidate.parent == candidate:
            raise RuntimeError(f"Could not find repository root (no {REPO_ROOT_MARKER} found in any parent of {this_file})")
        candidate = candidate.parent
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
    return candidate
