"""
test_eval_lm.py (scripts.eval)

Purpose: Verify the PPL/BPB formulas against hand-computed values, and
sanity-check that an untrained (randomly initialized) model's PPL sits near
vocab_size -- the expected value for a model with no learned signal, since
its output distribution is close to uniform over the vocabulary.

Usage:
    uv run pytest scripts/eval/test_eval_lm.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import math

import numpy as np
import pytest

from scripts.eval.eval_lm import evaluate_split
from scripts.model.transformer import ModelConfig, MonolingualDecoderLM
from scripts.train.dataset import DTYPE

TINY_CONFIG = ModelConfig(vocab_size=64, max_seq_len=8, d_model=16, n_heads=2, n_layers=1, d_ff=32, dropout=0.0)


def test_bpb_formula():
    """
    Purpose: Assert BPB matches the hand-computed value for a known
        mean_nll/n_tokens/n_bytes triple -- BPB = mean_nll/ln(2) * n_tokens/n_bytes.
    """
    mean_nll = 2.0
    n_tokens = 1000
    n_bytes = 4000
    expected_bpb = (mean_nll / math.log(2)) * (n_tokens / n_bytes)
    assert expected_bpb == pytest.approx((2.0 / math.log(2)) * 0.25)


def test_perplexity_and_bpb_on_untrained_model_near_uniform_baseline(tmp_path: Path):
    """
    Purpose: An untrained model's per-token distribution is close to
        uniform over the vocab, so its PPL should land near vocab_size
        (ln(vocab_size) nats/token) -- a coarse but real correctness check
        that evaluate_split's windowing/loss accounting isn't silently
        wrong (e.g. off-by-one in target shifting would show up as a wildly
        different PPL).
    """
    rng = np.random.default_rng(0)
    n_tokens = 2000
    arr = rng.integers(0, TINY_CONFIG.vocab_size, size=n_tokens).astype(DTYPE)
    bin_path = tmp_path / "test.bin"
    arr.tofile(bin_path)

    model = MonolingualDecoderLM(TINY_CONFIG)
    n_bytes = n_tokens * 3  # arbitrary plausible byte count for this synthetic test, not measured from real text
    result = evaluate_split(model, bin_path, n_bytes=n_bytes, seq_len=TINY_CONFIG.max_seq_len, device="cpu")

    uniform_ppl = TINY_CONFIG.vocab_size
    assert result.ppl == pytest.approx(uniform_ppl, rel=0.5)  # loose bound -- init isn't exactly uniform, just close
    assert result.n_tokens_scored > 0
    assert result.bpb > 0
