"""
test_ngram_model.py (scripts.processing.perplexity)

Purpose: Regression checks for NgramLanguageModel. The pure query-path
logic (perplexity() before fit(), or on empty text) needs no KenLM binary
and always runs. Anything that calls fit() shells out to lmplz/build_binary
at the hardcoded LMPLZ_BIN/BUILD_BINARY_BIN paths (this project's own
research node only) -- those tests are skipped wherever that binary isn't
present, rather than failing on an unrelated machine.

Usage:
    uv run pytest scripts/processing/perplexity/test_ngram_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import pytest

from scripts.processing.perplexity.ngram_model import LMPLZ_BIN, NgramLanguageModel


def test_perplexity_is_inf_when_unfit():
    model = NgramLanguageModel()
    assert model.perplexity("कुनै पनि पाठ यहाँ छ") == float("inf")


def test_perplexity_is_inf_for_empty_text(monkeypatch):
    model = NgramLanguageModel()
    monkeypatch.setattr(model, "_model", object())  # pretend fit() already ran
    assert model.perplexity("") == float("inf")


@pytest.mark.skipif(not LMPLZ_BIN.exists(), reason="kenlm lmplz binary not available on this machine")
def test_perplexity_orders_fluent_below_garbled():
    train_phrase = "म विद्यालय जान्छु र पढ्छु"
    model = NgramLanguageModel(order=2)
    model.fit([train_phrase] * 50)

    fluent_score = model.perplexity(train_phrase)
    garbled_score = model.perplexity("हात्ती सुन्तला रातो किताब हिजो बिहान")  # words unseen in training

    assert fluent_score < garbled_score
