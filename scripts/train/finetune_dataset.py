"""
finetune_dataset.py (scripts.train)

Purpose: Load a reasoning-finetuning JSONL split (ReasoningExample records
written by scripts/processing/synthetic/generate_reasoning.py) into
fixed-shape (x, y, loss_mask) tensors for supervised finetuning. Genuinely
different data contract from scripts/train/dataset.py's PackedTextDataset/
get_batch (random-crop windows over a flat, document-boundary-agnostic
token stream) -- finetuning needs each example's prompt/answer boundary
preserved so the loss can be masked to the answer span, and needs real
shuffled epochs over a small, finite example set rather than
infinite-with-replacement sampling over a huge corpus. New code for a
genuinely different job, not a duplicate of dataset.py.

Tokenization detail: prompt and answer are encoded *separately*
(`tokenizer.encode(prompt)`, `tokenizer.encode(answer) + [eos_id]`) then
concatenated as id lists, rather than encoding `prompt + answer` as one
string -- SentencePiece can retokenize differently right at a concatenation
seam depending on what follows, which would make the prompt/answer boundary
fuzzy. Concatenating separately-encoded ids guarantees an exact, known
boundary index for the loss mask.

Padding: right-padded to a fixed length using `eos_id` as filler -- neither
language's tokenizer has a dedicated pad token (SentencePiece's pad_id is
disabled, -1, for both). This is safe with right-padding and the model's
existing pure-causal mask: no real (non-padding) token ever attends to a
padding position, since padding only ever appears after all real content in
a right-padded sequence. Only the loss needs to ignore padding, which the
loss_mask (built here) already handles independent of token identity.

Usage:
    from scripts.train.finetune_dataset import ReasoningDataset, iter_batches
    ds = ReasoningDataset(jsonl_path, tokenizer, max_len=64, eos_id=2)
    for x, y, loss_mask in iter_batches(ds, batch_size=32, rng=random.Random(1337), device="cuda:0"):
        ...
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import json
import random
from dataclasses import dataclass

import numpy as np
import sentencepiece as spm
import torch


@dataclass
class FinetuneExample:
    """
    Purpose: One tokenized, padded/truncated finetuning example, ready to
        stack into a batch -- x/y are the standard next-token-prediction
        shift, loss_mask marks which y positions are answer tokens (1.0) vs
        prompt/padding (0.0).
    """

    x: np.ndarray  # (max_len,) int64
    y: np.ndarray  # (max_len,) int64
    loss_mask: np.ndarray  # (max_len,) float32
    prompt: str
    answer: str
    template_family: str


def _build_padded_ids(prompt_ids: list[int], answer_ids: list[int], max_len: int, pad_id: int) -> tuple[list[int], int, int]:
    """
    Purpose: Concatenate prompt_ids + answer_ids into an exactly
        (max_len + 1)-length id list (the +1 is so x=ids[:-1]/y=ids[1:] each
        come out to length max_len), truncating the *prompt* from the front
        if the combined length would exceed budget (keeps the tail of the
        prompt -- closest to the question -- and the entire answer intact),
        or right-padding with pad_id if there's room to spare.
    Parameters:
        prompt_ids, answer_ids: Already-tokenized id lists (answer_ids
            already includes its trailing eos).
        max_len: Target x/y length (see module docstring).
        pad_id: Filler id for right-padding (eos_id, per module docstring).
    Return: (ids, prompt_len_kept, answer_len_kept) -- ids has length
        exactly max_len + 1; prompt_len_kept/answer_len_kept are the actual
        (possibly truncated) lengths used, needed by the caller to build loss_mask.
    """
    total_needed = max_len + 1
    if len(answer_ids) > total_needed:
        # Pathological case (answer alone exceeds the budget) -- shouldn't happen
        # in practice (answers are 1-3 tokens), but truncate rather than crash.
        answer_ids = answer_ids[:total_needed]
    budget_for_prompt = total_needed - len(answer_ids)
    if len(prompt_ids) > budget_for_prompt:
        prompt_ids = prompt_ids[-budget_for_prompt:] if budget_for_prompt > 0 else []
    ids = list(prompt_ids) + list(answer_ids)
    pad_needed = total_needed - len(ids)
    if pad_needed > 0:
        ids = ids + [pad_id] * pad_needed
    return ids, len(prompt_ids), len(answer_ids)


class ReasoningDataset:
    """
    Purpose: All examples from one reasoning-finetuning split, pre-tokenized
        and padded to a fixed shape at construction time -- small dataset
        (thousands of short examples), so unlike PackedTextDataset there's
        no need for memmap/streaming; everything fits comfortably in memory.
    """

    def __init__(self, jsonl_path: Path, tokenizer: spm.SentencePieceProcessor, max_len: int):
        self.max_len = max_len
        pad_id = tokenizer.eos_id()
        self.examples: list[FinetuneExample] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                prompt_ids = tokenizer.encode(rec["prompt"], out_type=int)
                answer_ids = tokenizer.encode(rec["answer"], out_type=int) + [tokenizer.eos_id()]
                ids, prompt_len_kept, answer_len_kept = _build_padded_ids(prompt_ids, answer_ids, max_len, pad_id)

                x = np.array(ids[:max_len], dtype=np.int64)
                y = np.array(ids[1 : max_len + 1], dtype=np.int64)
                loss_mask = np.zeros(max_len, dtype=np.float32)
                answer_start = prompt_len_kept  # index into `ids` where the answer span begins
                answer_end = prompt_len_kept + answer_len_kept  # exclusive
                for t in range(max_len):
                    target_idx = t + 1  # y[t] == ids[target_idx]
                    if answer_start <= target_idx < answer_end:
                        loss_mask[t] = 1.0

                self.examples.append(FinetuneExample(x, y, loss_mask, rec["prompt"], rec["answer"], rec["template_family"]))

    def __len__(self) -> int:
        return len(self.examples)


def iter_batches(dataset: ReasoningDataset, batch_size: int, rng: random.Random, device: str) -> "list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]":
    """
    Purpose: One shuffled epoch over `dataset`, yielded as fixed-shape
        batches -- a real finite-epoch iterator (unlike
        scripts.train.dataset.get_batch's infinite random-crop-with-
        replacement sampling), since the finetuning set is small enough
        that a genuine epoch boundary is the right unit, and repeated
        exposure to every example (not just a random subset) matters for a
        few-thousand-example SFT run.
    Parameters:
        dataset: A ReasoningDataset.
        batch_size: Examples per batch (the final batch of an epoch may be smaller).
        rng: Seeded Random instance, for the per-epoch shuffle.
        device: e.g. "cuda:0".
    Return: List of (x, y, loss_mask) tensor batches, each (B, max_len) except
        loss_mask which is (B, max_len) float32.
    """
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    batches = []
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        examples = [dataset.examples[i] for i in batch_indices]
        x = torch.from_numpy(np.stack([e.x for e in examples]))
        y = torch.from_numpy(np.stack([e.y for e in examples]))
        loss_mask = torch.from_numpy(np.stack([e.loss_mask for e in examples]))
        if device.startswith("cuda"):
            x, y, loss_mask = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True), loss_mask.pin_memory().to(device, non_blocking=True)
        else:
            x, y, loss_mask = x.to(device), y.to(device), loss_mask.to(device)
        batches.append((x, y, loss_mask))
    return batches
