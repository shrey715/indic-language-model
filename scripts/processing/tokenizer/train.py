"""
train.py (scripts.processing.tokenizer)

Purpose: Shared BPE-tokenizer training logic used by both languages' entry
points (<lang>/tokenizer/train_tokenizer.py) and by sweep_tokenizer_vocab.py.
Trains via SentencePiece's BPE trainer (a pretrained tokenizer is disallowed
for this project, but training a fresh vocab via a library is fine -- the
vocab itself must be learned from this project's own corpus). Kept as pure
training/measurement logic with no per-language path assumptions, so
hindi/tokenizer/train_tokenizer.py and nepali/tokenizer/train_tokenizer.py
stay thin and identical in shape while training on fully independent data
(no shared vocab/weights) -- this module is shared *code*, not shared
*data*.

Config choices, mapped to the standard five-stage tokenizer pipeline
(normalizer -> pre-tokenizer -> model -> post-processor -> decoder):
  - Normalizer: normalization_rule_name="identity" -- the corpus is already
    NFC-normalized by scripts/processing/cleaning/normalization.py before
    this stage ever sees it (confirmed via a full-corpus scan: 0% of
    processed records were not already NFC-normalized). SentencePiece's
    default normalization ("nmt_nfkc") does NFKC, which is more aggressive
    than NFC and could alter Devanagari compatibility characters in ways
    this project hasn't verified are safe -- identity avoids re-normalizing
    on top of normalization already done deliberately upstream.
  - Pre-tokenizer: split_digits=True -- digit sequences split one digit per
    token (not merged into arbitrary multi-digit chunks), matching modern
    practice (GPT-4/Llama-class tokenizers all do this) for consistent
    numeric handling. Added 2026-08-17 after review against a five-stage
    tokenizer-pipeline framework flagged this as unset (defaulting to off);
    every currently-shipped tokenizer was retrained after this was added.
  - Model: model_type="bpe" (not SentencePiece's default unigram-LM mode) --
    project requirement. character_coverage=1.0 (not SentencePiece's more
    common <1.0 for large-alphabet languages): combined with
    byte_fallback=True, anything below 1.0 just trades "byte-fallback rate"
    for "vocab slots spent on rare chars" -- since byte_fallback already
    makes true <unk> impossible, there's no accuracy reason to leave any
    observed character un-seeded, and 1.0 measurably lowers byte-fallback
    rate (raised from 0.9995 alongside split_digits above, same review).
  - Model (byte_fallback=True): rare/unseen glyphs that still fall outside
    the (now 100%-coverage) seed vocab decompose to their UTF-8 bytes
    instead of becoming a permanent <unk> -- required by this project's
    no-pretrained-tokenizer constraint being satisfied without ever needing
    a real <unk> token.
  - Post-processor: none configured (no BOS/EOS) -- deliberately deferred to
    Phase 2's dataloader rather than baked into the tokenizer itself, since
    that's an architecture decision, not a vocabulary-learning one.
  - Decoder: SentencePiece's own decode(), round-trip-verified against
    every trained model (see notebooks/03_tokenizer_stats.ipynb's stress
    tests and scripts/processing/tokenizer/test_train.py).

VOCAB_SWEEP is the single source of truth for which vocab sizes get trained
and compared, for both languages -- kept here (not duplicated as a literal
list in each of hindi/tokenizer/train_tokenizer.py,
nepali/tokenizer/train_tokenizer.py, and sweep_tokenizer_vocab.py) so
"consistent sweep across languages" is structural, not just three lists that
happen to currently match. The final vocab choice must be justified via
fertility + UNK-rate measured on held-out text, not asserted upfront, which
a wide shared sweep serves better than a narrow one.

Values are exact powers of two (2**12 through 2**16), not round decimal
thousands -- vocab/embedding dimensions that are powers of two align
cleanly with GPU tensor-core and memory-allocation boundaries. This means
consecutive sweep points double rather than stepping by 1.5x, so there's no
in-between point at e.g. "24k" -- a real, accepted tradeoff for clean
hardware alignment over finer sweep granularity.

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
import math
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List

import sentencepiece as spm

HELD_OUT_SAMPLE_SIZE = 20_000

CHARACTER_COVERAGE = 1.0
MODEL_TYPE = "bpe"
NORMALIZATION_RULE = "identity"
SPLIT_DIGITS = True
VOCAB_SWEEP = [4_096, 8_192, 16_384, 32_768, 65_536]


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
        split_digits=SPLIT_DIGITS,
        input_sentence_size=0,  # 0 = use every line in corpus_path, no subsampling
        train_extremely_large_corpus=True,
    )


@dataclass
class FertilityStats:
    """
    Purpose: Summary of how a trained tokenizer performs on a held-out text
        sample -- the measurements the vocab sweep is judged on, not
        asserted upfront.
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
    chars_per_token: float  # characters in the original text per token -- higher means more compact (token compression efficiency)
    compression_bytes_per_token: float  # UTF-8 bytes in the original text per token -- higher means more compact
    subword_entropy: float  # Shannon entropy (bits) of the token-frequency distribution -- higher means more balanced vocab usage, not skewed onto a few dominant pieces
    single_token_retention_rate: float  # fraction of distinct words that encode as exactly one token on their own (STRR)
    bits_per_byte: float  # subword_entropy / compression_bytes_per_token -- entropy-based bits needed per byte of *original* text, comparable across vocab sizes/languages unlike a raw per-token count


def measure_fertility(model_path: Path, texts: Iterable[str]) -> FertilityStats:
    """
    Purpose: Score a trained tokenizer's full metric suite against a
        held-out text sample -- fertility/UNK/byte-fallback (the vocab
        sweep's core criteria), compression (chars and bytes per token),
        subword entropy (how evenly vocab usage is distributed), and
        single-token retention rate (STRR: how often a whole word survives
        as one piece).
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
    total_chars = 0
    total_bytes = 0
    piece_counts: Counter[str] = Counter()
    seen_words: set[str] = set()
    single_token_words = 0

    for text in texts:
        text_words = text.split()
        words += len(text_words)
        total_chars += len(text)
        total_bytes += len(text.encode("utf-8"))

        pieces: List[str] = sp.encode(text, out_type=str)
        tokens += len(pieces)
        piece_counts.update(pieces)
        for piece in pieces:
            piece_id = sp.piece_to_id(piece)
            if piece_id == unk_id:
                unk_tokens += 1
            elif piece.startswith("<0x") and piece.endswith(">"):
                byte_fallback_tokens += 1

        for word in text_words:
            if word in seen_words:
                continue
            seen_words.add(word)
            if len(sp.encode(word, out_type=str)) == 1:
                single_token_words += 1

    subword_entropy = 0.0
    total_piece_occurrences = sum(piece_counts.values())
    if total_piece_occurrences:
        for count in piece_counts.values():
            p = count / total_piece_occurrences
            subword_entropy -= p * math.log2(p)

    compression_bytes_per_token = total_bytes / tokens if tokens else 0.0

    return FertilityStats(
        vocab_size=sp.vocab_size(),
        words=words,
        tokens=tokens,
        fertility=tokens / words if words else float("inf"),
        unk_tokens=unk_tokens,
        unk_rate=unk_tokens / tokens if tokens else 0.0,
        byte_fallback_tokens=byte_fallback_tokens,
        byte_fallback_rate=byte_fallback_tokens / tokens if tokens else 0.0,
        chars_per_token=total_chars / tokens if tokens else 0.0,
        compression_bytes_per_token=compression_bytes_per_token,
        subword_entropy=subword_entropy,
        bits_per_byte=subword_entropy / compression_bytes_per_token if compression_bytes_per_token else 0.0,
        single_token_retention_rate=single_token_words / len(seen_words) if seen_words else 0.0,
    )


def load_held_out_texts(val_jsonl: Path, limit: int) -> List[str]:
    """
    Purpose: Load up to `limit` cleaned document texts from a val.jsonl
        split, for fertility/UNK-rate measurement.
    Parameters:
        val_jsonl: Path to <lang>/data/processed/val/val.jsonl.
        limit: Maximum documents to load.
    Return: List of cleaned document texts.
    """
    texts = []
    with open(val_jsonl, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            text = json.loads(line).get("text", "")
            if text:
                texts.append(text)
    return texts


def measure_existing_sweep(repo_root: Path, lang: str, held_out_sample_size: int = HELD_OUT_SAMPLE_SIZE) -> List[FertilityStats]:
    """
    Purpose: Re-measure fertility/UNK-rate for every VOCAB_SWEEP size that
        already has a trained model on disk for one language, without
        retraining anything. Promoted from one-off recovery code used to
        rebuild the tokenizer sweep report after sweep_tokenizer_vocab.py's
        own documented parallel-run clobber bug (running --lang hindi and
        --lang nepali as separate processes overwrites each other's section
        of a shared report file) -- this is now the report generator's own
        source of sweep numbers, so it never depends on that report file
        having been freshly (or correctly) written by a prior run.
    Parameters:
        repo_root: Repository root path.
        lang: Language name ("hindi" or "nepali").
        held_out_sample_size: Max held-out documents to measure against.
    Return: List of FertilityStats, one per already-trained VOCAB_SWEEP size, in sweep order.
    """
    val_jsonl = repo_root / lang / "data" / "processed" / "val" / "val.jsonl"
    held_out_texts = load_held_out_texts(val_jsonl, held_out_sample_size)

    results = []
    for vocab_size in VOCAB_SWEEP:
        model_path = repo_root / lang / "tokenizer" / "models" / f"{lang}_bpe_{vocab_size}.model"
        if not model_path.exists():
            continue
        results.append(measure_fertility(model_path, held_out_texts))
    return results
