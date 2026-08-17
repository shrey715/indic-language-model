"""
test_filter.py (scripts.processing.perplexity)

Purpose: Regression checks for PerplexityFilter's percentile-threshold
calibration logic -- the actual selection math is deterministic and worth
pinning independent of KenLM. The underlying NgramLanguageModel's fit()/
perplexity() are monkeypatched with canned scores so these tests need no
real KenLM binary at all (unlike test_ngram_model.py's fit()-based case).
build_calibrated_filter() itself reads real manual-source records and is
corpus-dependent -- not a unit-test target, left to integration-level
verification (e.g. export.py's own run).

Usage:
    uv run pytest scripts/processing/perplexity/test_filter.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

from scripts.processing.perplexity.filter import PerplexityFilter


def test_fit_sets_threshold_at_percentile(monkeypatch):
    filt = PerplexityFilter(reject_percentile=90.0)
    monkeypatch.setattr(filt.model, "fit", lambda texts: None)
    calibration_scores = {f"doc{i}": float(i) for i in range(10)}  # scores 0..9
    monkeypatch.setattr(filt.model, "perplexity", lambda text: calibration_scores[text])

    filt.fit(train_texts=["doc0"], calibration_texts=list(calibration_scores.keys()))

    # 10 sorted scores [0..9], 90th percentile index = int(10 * 0.9) = 9 -> scores[9] == 9.0
    assert filt.threshold == 9.0


def test_fit_with_no_calibration_texts_leaves_threshold_at_inf(monkeypatch):
    filt = PerplexityFilter()
    monkeypatch.setattr(filt.model, "fit", lambda texts: None)

    filt.fit(train_texts=["doc0"], calibration_texts=[])

    assert filt.threshold == float("inf")


def test_is_high_perplexity_compares_against_threshold(monkeypatch):
    filt = PerplexityFilter()
    filt.threshold = 50.0
    monkeypatch.setattr(filt.model, "perplexity", lambda text: 100.0 if text == "bad" else 10.0)

    is_high, score = filt.is_high_perplexity("bad")
    assert is_high is True
    assert score == 100.0

    is_high, score = filt.is_high_perplexity("good")
    assert is_high is False
    assert score == 10.0
