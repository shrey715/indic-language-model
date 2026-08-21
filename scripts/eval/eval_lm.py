"""
eval_lm.py (scripts.eval)

Purpose: Compute perplexity (PPL) and bits-per-byte (BPB) for a trained
checkpoint over a full binarized split (val or test), evaluated
deterministically with sequential non-overlapping windows -- unlike
training's random-crop sampling, a reported metric must cover the whole
split exactly once, not a random subsample.

Formulas (per the assignment spec):
    PPL = exp(mean_token_nll)
    BPB = mean_token_nll / ln(2) * (n_tokens_scored / n_bytes)
where mean_token_nll is the average cross-entropy loss in nats/token, and
n_bytes is the UTF-8 byte length of the original (pre-tokenization) text for
the tokens scored -- read from <lang>/data/binarized/meta.json (written by
scripts/train/dataset.write_meta), not recomputed here.

Usage:
    from scripts.eval.eval_lm import evaluate_split
    result = evaluate_split(model, data_dir / "test.bin", n_bytes=meta["splits"]["test"]["n_bytes"], seq_len=512, device="cuda:0")
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from scripts.model.transformer import MonolingualDecoderLM
from scripts.train.dataset import DTYPE


@dataclass
class LMEvalResult:
    """
    Purpose: PPL/BPB result for one split, plus the raw counts that produced
        it -- kept alongside the metrics themselves so the report can cite
        exactly how many tokens/bytes a number was computed over.
    """

    n_tokens_scored: int
    n_bytes: int
    mean_nll: float
    ppl: float
    bpb: float


def evaluate_split(model: MonolingualDecoderLM, bin_path: Path, n_bytes: int, seq_len: int, device: str, batch_size: int = 32) -> LMEvalResult:
    """
    Purpose: Score every token in a binarized split exactly once (sequential
        non-overlapping seq_len windows, batched), returning mean NLL,
        PPL, and BPB.
    Parameters:
        model: A MonolingualDecoderLM with loaded weights, already on device.
        bin_path: Path to the split's .bin memmap (e.g. test.bin).
        n_bytes: UTF-8 byte length of the split's source text, from meta.json.
        seq_len: Window length (model_config.max_seq_len).
        device: e.g. "cuda:0".
        batch_size: Windows per forward pass (throughput only, doesn't
            affect the result).
    Return: LMEvalResult.
    """
    model.eval()
    data = np.memmap(bin_path, dtype=DTYPE, mode="r")
    n_windows = (len(data) - 1) // seq_len  # each window needs seq_len+1 tokens (input + shifted target)

    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for batch_start in range(0, n_windows, batch_size):
            window_ids = list(range(batch_start, min(batch_start + batch_size, n_windows)))
            xs, ys = [], []
            for w in window_ids:
                start = w * seq_len
                xs.append(data[start : start + seq_len].astype(np.int64))
                ys.append(data[start + 1 : start + 1 + seq_len].astype(np.int64))
            x = torch.from_numpy(np.stack(xs)).to(device)
            y = torch.from_numpy(np.stack(ys)).to(device)

            logits, _ = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum")
            total_nll += loss.item()
            total_tokens += y.numel()

    mean_nll = total_nll / total_tokens
    ppl = math.exp(mean_nll)
    bpb = (mean_nll / math.log(2)) * (total_tokens / n_bytes)
    return LMEvalResult(n_tokens_scored=total_tokens, n_bytes=n_bytes, mean_nll=mean_nll, ppl=ppl, bpb=bpb)
