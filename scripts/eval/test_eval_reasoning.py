"""
test_eval_reasoning.py (scripts.eval)

Purpose: Tests for the reasoning-eval scoring logic (score_predictions,
normalize_answer, build_paired_qualitative) -- deliberately decoupled from
generation (no real model involved), using canned predictions to isolate
scoring correctness from model quality.

Usage:
    uv run pytest scripts/eval/test_eval_reasoning.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

from scripts.eval.eval_reasoning import build_paired_qualitative, normalize_answer, score_predictions

EXAMPLES = [
    {"prompt": "p1", "answer": " राम", "template_family": "pairwise_symbolic"},
    {"prompt": "p2", "answer": " श्याम", "template_family": "pairwise_symbolic"},
    {"prompt": "p3", "answer": " मोहन", "template_family": "transitive_3"},
    {"prompt": "p4", "answer": "हाँ", "template_family": "pairwise_numeric"},
]


def test_normalize_answer_strips_whitespace_and_trailing_punctuation():
    assert normalize_answer(" राम ") == "राम"
    assert normalize_answer("राम।") == "राम"
    assert normalize_answer("  राम.. ") == "राम"
    assert normalize_answer("राम") == normalize_answer(" राम। ")


def test_score_predictions_all_correct():
    predictions = [ex["answer"] for ex in EXAMPLES]  # exact echo of gold
    result = score_predictions(EXAMPLES, predictions)
    assert result.exact_match == 1.0
    assert result.n_examples == 4
    assert all(v == 1.0 for v in result.per_family.values())


def test_score_predictions_all_wrong():
    predictions = ["गलत"] * len(EXAMPLES)
    result = score_predictions(EXAMPLES, predictions)
    assert result.exact_match == 0.0
    assert all(v == 0.0 for v in result.per_family.values())


def test_score_predictions_mixed_and_whitespace_tolerant():
    predictions = [" राम। ", "गलत", " मोहन", "हाँ।"]  # first/third/fourth correct (with noise), second wrong
    result = score_predictions(EXAMPLES, predictions)
    assert result.exact_match == 0.75
    assert result.per_family["pairwise_symbolic"] == 0.5  # 1 of 2 correct
    assert result.per_family["transitive_3"] == 1.0
    assert result.per_family["pairwise_numeric"] == 1.0


def test_score_predictions_qualitative_sample_respects_n():
    predictions = [ex["answer"] for ex in EXAMPLES]
    result = score_predictions(EXAMPLES, predictions, n_qualitative=2)
    assert len(result.qualitative) == 2
    assert result.qualitative[0]["correct"] is True


def test_score_predictions_length_mismatch_raises():
    try:
        score_predictions(EXAMPLES, ["only one"])
        assert False, "expected an assertion error for mismatched lengths"
    except AssertionError:
        pass


def test_build_paired_qualitative():
    pretrained_preds = ["गलत", "गलत", " मोहन", "गलत"]
    finetuned_preds = [ex["answer"] for ex in EXAMPLES]
    rows = build_paired_qualitative(EXAMPLES, pretrained_preds, finetuned_preds, n=10)
    assert len(rows) == 4
    assert rows[0]["correct_pretrained"] is False
    assert rows[0]["correct_finetuned"] is True
    assert rows[2]["correct_pretrained"] is True  # pretrained happened to get transitive_3 right too
    assert rows[2]["correct_finetuned"] is True


def test_build_paired_qualitative_respects_n():
    preds = [ex["answer"] for ex in EXAMPLES]
    rows = build_paired_qualitative(EXAMPLES, preds, preds, n=1)
    assert len(rows) == 1
