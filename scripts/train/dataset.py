"""
dataset.py (scripts.train)

Purpose: Turn a language's cleaned train/val/test JSONL (one {"text": ...}
record per line, as written by Phase 1's clean_and_split.py) into a flat
uint16 np.memmap binary shard for zero-overhead pretraining dataloading, plus
the random-crop windowed dataset/batch sampler that reads from it. Shared
between both languages -- only the JSONL path, tokenizer model, and output
path differ per language, supplied by the thin wrapper (<lang>/train/binarize.py).

Document-boundary decision (must be explicit, not left implicit): Phase 1's
tokenizer training deliberately left BOS/EOS unconfigured ("Post-processor:
none configured -- deferred to Phase 2's dataloader," see
scripts/processing/tokenizer/train.py's module docstring). This module
resolves that deferral: documents are concatenated back-to-back into one
flat token stream with **no reserved separator token id**. At |V|=8192 with
byte_fallback already claiming a meaningful slice of the id space, there is
no vocab slot that's obviously "free" to repurpose as a boundary marker
without retraining the tokenizer, and a majority of nanoGPT-scale pretraining
setups skip a separator anyway -- the cost is that a small fraction of
512-token training windows straddle a document boundary, which is standard
practice at this corpus/window scale and not worth the vocab/retraining cost
to avoid.

Usage:
    from scripts.train.dataset import binarize_split, PackedTextDataset, get_batch
    stats = binarize_split(jsonl_path, tokenizer_model_path, out_bin_path)
    data = np.memmap(out_bin_path, dtype=np.uint16, mode="r")
    x, y = get_batch(data, seq_len=512, batch_size=64, device="cuda:0")
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import json
import time
from dataclasses import dataclass

import numpy as np
import sentencepiece as spm
import torch

# uint16 covers any vocab_size up to 65,536 -- Phase 1's largest swept size --
# with room to spare for the production |V|=8192 tokenizer.
DTYPE = np.uint16
BINARIZE_LOG_EVERY = 200_000  # documents


@dataclass
class BinarizeStats:
    """
    Purpose: Result of binarizing one split, for the pipeline log and the
        report's data-pipeline section.
    """

    n_docs: int
    n_tokens: int
    n_bytes: int  # UTF-8 byte length of the source text, for the BPB metric (scripts/eval/eval_lm.py)
    out_path: Path


def binarize_split(jsonl_path: Path, tokenizer_model_path: Path, out_bin_path: Path) -> BinarizeStats:
    """
    Purpose: Tokenize every document in a cleaned split JSONL with the
        language's trained SentencePiece tokenizer and write the
        concatenated token ids as a flat uint16 np.memmap (see module
        docstring for the no-separator document-boundary decision).
    Parameters:
        jsonl_path: Path to a cleaned {train,val,test}.jsonl.
        tokenizer_model_path: Path to the language's chosen .model file
            (hindi_bpe_8192.model / nepali_bpe_8192.model).
        out_bin_path: Destination .bin path; parent dirs are created.
    Return: BinarizeStats with the resulting document/token counts.
    """
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer_model_path))
    out_bin_path.parent.mkdir(parents=True, exist_ok=True)

    # Two passes: first tally total token count so the memmap can be
    # allocated at its final size up front (a single flat array, not a
    # list-of-arrays concatenation, which would double peak memory at this
    # corpus scale), second pass fills it in.
    n_docs = 0
    n_tokens = 0
    n_bytes = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            text = json.loads(line).get("text", "")
            if not text:
                continue
            n_tokens += len(sp.encode(text, out_type=int))
            n_bytes += len(text.encode("utf-8"))
            n_docs += 1
            if n_docs % BINARIZE_LOG_EVERY == 0:
                print(f"  [pass 1/2] {n_docs:,} docs scanned, {n_tokens:,} tokens so far...")

    arr = np.memmap(out_bin_path, dtype=DTYPE, mode="w+", shape=(n_tokens,))
    write_pos = 0
    written_docs = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            text = json.loads(line).get("text", "")
            if not text:
                continue
            ids = sp.encode(text, out_type=int)
            arr[write_pos : write_pos + len(ids)] = ids
            write_pos += len(ids)
            written_docs += 1
            if written_docs % BINARIZE_LOG_EVERY == 0:
                print(f"  [pass 2/2] {written_docs:,} docs written, {write_pos:,} tokens so far...")
    arr.flush()

    assert write_pos == n_tokens, f"token count mismatch: expected {n_tokens}, wrote {write_pos}"

    return BinarizeStats(n_docs=n_docs, n_tokens=n_tokens, n_bytes=n_bytes, out_path=out_bin_path)


def write_meta(meta_path: Path, lang: str, tokenizer_model_path: Path, split_stats: dict[str, BinarizeStats]) -> None:
    """
    Purpose: Write meta.json alongside the binarized shards, recording the
        token counts per split and which tokenizer produced them -- the
        source of truth phase2_figs.py and the report read from rather than
        re-deriving.
    Parameters:
        meta_path: Destination meta.json path.
        lang: "hindi" or "nepali".
        tokenizer_model_path: Path to the .model file used.
        split_stats: {"train": BinarizeStats, "val": ..., "test": ...}.
    Return: None.
    """
    payload = {
        "lang": lang,
        "tokenizer_model": str(tokenizer_model_path),
        "dtype": str(np.dtype(DTYPE)),
        "splits": {
            split: {"n_docs": stats.n_docs, "n_tokens": stats.n_tokens, "n_bytes": stats.n_bytes, "path": str(stats.out_path)}
            for split, stats in split_stats.items()
        },
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


class PackedTextDataset:
    """
    Purpose: Thin wrapper around a binarized uint16 memmap array, exposing
        its length in valid window-start offsets. The actual sampling is
        done by get_batch() (nanoGPT-style, random-crop with replacement) --
        this class exists mainly so callers don't pass the raw array and
        seq_len around separately.
    """

    def __init__(self, bin_path: Path, seq_len: int):
        self.data = np.memmap(bin_path, dtype=DTYPE, mode="r")
        self.seq_len = seq_len

    def __len__(self) -> int:
        return max(0, len(self.data) - self.seq_len - 1)


def get_batch(data: np.memmap, seq_len: int, batch_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Purpose: Sample a batch of random-crop (x, y) windows from a flat
        token-id array for next-token-prediction training -- standard
        nanoGPT get_batch pattern. Sampling is with replacement across the
        flat stream (no epoch bookkeeping needed at this corpus scale; see
        scripts/train/pretrain.py for the step-budget arithmetic this
        implies).
    Parameters:
        data: Flat uint16 memmap (or ndarray) of token ids.
        seq_len: Window length (max_seq_len).
        batch_size: Number of windows to sample.
        device: Target device for the returned tensors (e.g. "cuda:0").
    Return: (x, y), both (batch_size, seq_len) int64 tensors on device;
        y is x shifted by one position (the next-token target).
    """
    max_start = len(data) - seq_len - 1
    starts = np.random.randint(0, max_start, size=batch_size)
    x = np.stack([data[i : i + seq_len].astype(np.int64) for i in starts])
    y = np.stack([data[i + 1 : i + 1 + seq_len].astype(np.int64) for i in starts])
    x_t = torch.from_numpy(x)
    y_t = torch.from_numpy(y)
    if device.startswith("cuda"):
        x_t = x_t.pin_memory().to(device, non_blocking=True)
        y_t = y_t.pin_memory().to(device, non_blocking=True)
    else:
        x_t = x_t.to(device)
        y_t = y_t.to(device)
    return x_t, y_t
