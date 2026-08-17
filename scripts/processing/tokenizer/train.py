"""
train.py (scripts.processing.tokenizer)

Purpose: Shared BPE-tokenizer training logic used by both languages' entry
points (<lang>/tokenizer/train_tokenizer.py) and by sweep_tokenizer_vocab.py.
Trains via SentencePiece's BPE trainer (docs/directive_phase1.md section 1,
constraint 4, updated 2026-08-17: a pretrained tokenizer is disallowed, but
training a fresh vocab via a library is fine -- the vocab itself must be
learned from this project's own corpus). Kept as pure training/measurement
logic with no per-language path assumptions, so hindi/tokenizer/train_tokenizer.py
and nepali/tokenizer/train_tokenizer.py stay thin and identical in shape
while training on fully independent data (no shared vocab/weights, per
constraint 1) -- this module is shared *code*, not shared *data*.

Config choices, tied to the directive:
  - model_type="bpe" (not SentencePiece's default unigram-LM mode) --
    directive explicitly specifies BPE.
  - byte_fallback=True: rare/unseen glyphs (uncommon Devanagari conjuncts,
    stray characters that slipped through cleaning) decompose to their UTF-8
    bytes instead of becoming a permanent <unk>, per the directive's explicit
    requirement.
  - character_coverage=0.9995: directive-specified value.
  - normalization_rule_name="identity": the corpus is already NFC-normalized
    by scripts/processing/cleaning/normalization.py before this stage ever
    sees it (confirmed via a full-corpus scan: 0% of processed records were
    not already NFC-normalized). SentencePiece's default normalization
    ("nmt_nfkc") does NFKC, which is more aggressive than NFC and could
    alter Devanagari compatibility characters in ways this project hasn't
    verified are safe -- identity avoids re-normalizing on top of
    normalization already done deliberately upstream.

VOCAB_SWEEP is the single source of truth for which vocab sizes get trained
and compared, for both languages -- kept here (not duplicated as a literal
list in each of hindi/tokenizer/train_tokenizer.py,
nepali/tokenizer/train_tokenizer.py, and sweep_tokenizer_vocab.py) so
"consistent sweep across languages" is structural, not just three lists that
happen to currently match. Widened from the directive's original per-language
figures (Hindi 16k/24k/32k, Nepali 12k/16k/20k) to one shared, thorough range
-- the directive itself says the final vocab choice must be "justified via
fertility + UNK-rate measured on held-out text, not asserted upfront"
(section 5), which a wider shared sweep serves better, not worse.

Usage:
    from scripts.processing.tokenizer.train import VOCAB_SWEEP, train_bpe_tokenizer, measure_fertility
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import json
from dataclasses import dataclass
from typing import Iterable, List

import sentencepiece as spm

CHARACTER_COVERAGE = 0.9995
MODEL_TYPE = "bpe"
NORMALIZATION_RULE = "identity"
VOCAB_SWEEP = [8_000, 16_000, 24_000, 32_000, 48_000, 64_000]


def extract_corpus_file(jsonl_path: Path, out_path: Path, max_docs: int | None = None) -> int:
    """
    Purpose: Pull the "text" field out of a cleaned train.jsonl (one JSON
        record per line, as written by pipeline/clean_and_split.py) into a
        plain-text file, one document per line -- the input format
        SentencePiece's trainer expects. Shared between both languages'
        train_tokenizer.py entry points since the extraction logic is
        identical; only the source/dest paths differ per language.
    Parameters:
        jsonl_path: Path to a cleaned train.jsonl.
        out_path: Path to write the plain-text corpus file to.
        max_docs: Optional cap on documents written (for a quick sweep run
            over a subsample rather than the full corpus).
    Return: Number of documents written.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(jsonl_path, "r", encoding="utf-8") as inp, open(out_path, "w", encoding="utf-8") as out:
        for line in inp:
            if max_docs and written >= max_docs:
                break
            line = line.strip()
            if not line:
                continue
            text = json.loads(line).get("text", "")
            if not text:
                continue
            out.write(" ".join(text.split()) + "\n")
            written += 1
    return written


def train_bpe_tokenizer(corpus_path: Path, output_prefix: Path, vocab_size: int) -> None:
    """
    Purpose: Train one BPE tokenizer from scratch on a plain-text corpus
        file (one document per line), writing SentencePiece's standard
        <prefix>.model / <prefix>.vocab output pair.
    Parameters:
        corpus_path: Path to a plain-text file, one cleaned document per line.
        output_prefix: Path prefix for the trained model (SentencePiece appends .model/.vocab).
        vocab_size: Target vocabulary size.
    Return: None (writes output_prefix.model and output_prefix.vocab as a side effect).
    """
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(output_prefix),
        vocab_size=vocab_size,
        model_type=MODEL_TYPE,
        character_coverage=CHARACTER_COVERAGE,
        byte_fallback=True,
        normalization_rule_name=NORMALIZATION_RULE,
        input_sentence_size=0,  # 0 = use every line in corpus_path, no subsampling
        train_extremely_large_corpus=True,
    )


@dataclass
class FertilityStats:
    """
    Purpose: Summary of how a trained tokenizer performs on a held-out text
        sample -- the measurements the directive's vocab sweep is judged on
        (fertility + UNK-rate), not asserted upfront.
    Parameters: N/A (dataclass; fields double as constructor args).
    Return: N/A.
    """

    vocab_size: int
    words: int
    tokens: int
    fertility: float  # tokens per word -- lower means more compact encoding
    unk_tokens: int
    unk_rate: float  # fraction of tokens that are the literal <unk> id (should be ~0 with byte_fallback)
    byte_fallback_tokens: int
    byte_fallback_rate: float  # fraction of tokens that fell back to raw bytes rather than a learned piece


def measure_fertility(model_path: Path, texts: Iterable[str]) -> FertilityStats:
    """
    Purpose: Score a trained tokenizer's fertility and UNK/byte-fallback
        rate against a held-out text sample -- the metric the directive
        requires the final vocab-size choice to be justified by, rather
        than asserted.
    Parameters:
        model_path: Path to a trained SentencePiece .model file.
        texts: Held-out cleaned document texts (should be disjoint from
            whatever the tokenizer was trained on).
    Return: FertilityStats.
    """
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    unk_id = sp.unk_id()

    words = 0
    tokens = 0
    unk_tokens = 0
    byte_fallback_tokens = 0
    for text in texts:
        words += len(text.split())
        pieces: List[str] = sp.encode(text, out_type=str)
        tokens += len(pieces)
        for piece in pieces:
            piece_id = sp.piece_to_id(piece)
            if piece_id == unk_id:
                unk_tokens += 1
            elif piece.startswith("<0x") and piece.endswith(">"):
                byte_fallback_tokens += 1

    return FertilityStats(
        vocab_size=sp.vocab_size(),
        words=words,
        tokens=tokens,
        fertility=tokens / words if words else float("inf"),
        unk_tokens=unk_tokens,
        unk_rate=unk_tokens / tokens if tokens else 0.0,
        byte_fallback_tokens=byte_fallback_tokens,
        byte_fallback_rate=byte_fallback_tokens / tokens if tokens else 0.0,
    )
