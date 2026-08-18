"""
train.py (scripts.processing.tokenizer)

Purpose: Shared BPE-tokenizer training and measurement logic used by both
languages' entry points (<lang>/tokenizer/train_tokenizer.py) and by
sweep_tokenizer_vocab.py. A pretrained tokenizer is disallowed for this
project, but training a fresh vocab via a library is fine -- the vocab
itself must be learned from this project's own corpus. Kept per-language-
path-agnostic so both entry points stay thin and train on fully independent
data (no shared vocab/weights): this module is shared code, not shared data.

Config choices (normalizer -> pre-tokenizer -> model -> post-processor -> decoder):
  - Normalizer: "identity". The corpus is already NFC-normalized upstream
    (normalization.py); SentencePiece's default NFKC normalization is more
    aggressive and could alter Devanagari characters in unverified ways.
  - Pre-tokenizer: split_digits=True, matching GPT-4/Llama-class tokenizers.
    This only sets the initial pre-tokenization boundary -- BPE can still
    re-merge digits into multi-digit pieces during training (e.g. years
    like "२०१९" end up as single tokens), which is expected and desirable.
  - Model: model_type="bpe" (project requirement, not SentencePiece's
    default unigram mode). character_coverage=1.0, since with
    byte_fallback=True already ruling out a true <unk>, leaving any
    observed character un-seeded only trades a lower byte-fallback rate for
    unused vocab slots.
  - Model, base-alphabet seeding: character_coverage=1.0 alone still missed
    a handful of genuinely rare Devanagari characters at inference time.
    SentencePiece's own fix for this, `required_chars`, crashes this
    project's installed sentencepiece==0.2.2, so instead the trainer's
    input includes a synthetic seed file (BASE_ALPHABET_SEED_TEXT, written
    by _write_base_alphabet_seed_file) containing every character
    devanagari_filter.strip_to_devanagari's allow-list permits, built from
    that module's own constants so it can't drift out of sync. ASCII
    digits are deliberately excluded: normalization.py already converts
    every Western digit to Devanagari before this stage, so seeding them
    would spend vocab slots on content the corpus essentially never
    contains.
  - Held-out measurement: normalize_for_tokenizer() is the one
    whitespace-normalization path used both at training time and at
    measurement time, so a held-out sample is never compared against a
    tokenizer using different whitespace handling than it was trained on.
  - Model (byte_fallback=True): any glyph outside the seeded vocab
    decomposes to UTF-8 bytes instead of becoming a permanent <unk>.
  - Post-processor: none configured (no BOS/EOS) -- deferred to Phase 2's
    dataloader, since that is an architecture decision, not a
    vocabulary-learning one.
  - Decoder: SentencePiece's own decode(), round-trip verified against every
    trained model (see test_train.py and notebooks/03_tokenizer_stats.ipynb).

VOCAB_SWEEP is the single source of truth for which vocab sizes get trained
and compared for both languages, so a consistent sweep is structural rather
than three lists that happen to match. Values are exact powers of two
(2**12 through 2**16) to align with GPU tensor-core/memory boundaries; the
final vocab choice is justified from fertility/UNK-rate measured on
held-out text, not asserted upfront.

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
import tempfile
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List

import sentencepiece as spm

from scripts.processing.cleaning.devanagari_filter import (
    ALLOWED_PUNCTUATION,
    DEVANAGARI_BLOCK,
    ZERO_WIDTH_JOINERS,
)

HELD_OUT_SAMPLE_SIZE = 20_000

CHARACTER_COVERAGE = 1.0
MODEL_TYPE = "bpe"
NORMALIZATION_RULE = "identity"
SPLIT_DIGITS = True
VOCAB_SWEEP = [4_096, 8_192, 16_384, 32_768, 65_536]


def _expand_unicode_range(range_str: str) -> str:
    """
    Purpose: Expand a regex-character-class-style "X-Y" range string (as
        used by devanagari_filter.py's allow-list constants) into the full
        literal string of characters it denotes.
    Parameters:
        range_str: A two-character-plus-hyphen range, e.g. "ऀ-ॿ" or "0-9".
    Return: The expanded literal character string.
    """
    start, end = range_str.split("-")
    return "".join(chr(c) for c in range(ord(start), ord(end) + 1))


# Base-alphabet seed text: see module docstring's "base-alphabet seeding"
# note. Scoped to exactly what strip_to_devanagari's allow-list permits,
# built from that module's own constants so it tracks the allow-list
# automatically. ASCII digits excluded -- normalization.py already
# canonicalizes Western digits to Devanagari before this stage runs, so the
# corpus essentially never contains one.
BASE_ALPHABET_SEED_TEXT = (
    _expand_unicode_range(DEVANAGARI_BLOCK)
    + ZERO_WIDTH_JOINERS
    + ALLOWED_PUNCTUATION.replace("\\", "")
)
BASE_ALPHABET_SEED_REPEAT = 10_000


def _write_base_alphabet_seed_file(tmp_dir: Path) -> Path:
    """
    Purpose: Write a small synthetic corpus file containing every character
        BASE_ALPHABET_SEED_TEXT covers (everything devanagari_filter.py's
        allow-list can let through cleaning), repeated enough times that
        every character clears whatever frequency floor SentencePiece's
        train_extremely_large_corpus counting path uses -- passed to the
        trainer as a second input file alongside the real corpus, so
        character_coverage=1.0 reliably seeds a single-character piece for
        every reachable codepoint rather than only the ones common enough
        to be reliably counted.
    Parameters:
        tmp_dir: Directory to write the seed file into (deleted by the caller).
    Return: Path to the written seed file.
    """
    seed_path = tmp_dir / "_base_alphabet_seed.txt"
    with open(seed_path, "w", encoding="utf-8") as f:
        for ch in BASE_ALPHABET_SEED_TEXT:
            for _ in range(BASE_ALPHABET_SEED_REPEAT):
                f.write(ch + "\n")
    return seed_path


def normalize_for_tokenizer(text: str) -> str:
    """
    Purpose: Collapse every whitespace run (newlines, NBSP, and other
        Unicode space variants the cleaning allow-list permits) down to
        single ASCII spaces. The one normalization path used both at
        training time and at measurement time, so a held-out sample is
        never compared against a tokenizer using different whitespace
        handling than it was trained on. Also required structurally for
        training: SentencePiece's plain-text input is one-document-per-line,
        so a raw embedded newline would otherwise end a line mid-document.
    Parameters:
        text: Raw document text (already cleaned/filtered upstream).
    Return: Whitespace-normalized text, ready for corpus-file writing or
        direct tokenizer encode() calls alike.
    """
    return " ".join(text.split())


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
            out.write(normalize_for_tokenizer(text) + "\n")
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
    with tempfile.TemporaryDirectory() as tmp_dir:
        seed_path = _write_base_alphabet_seed_file(Path(tmp_dir))
        spm.SentencePieceTrainer.train(
            input=[str(corpus_path), str(seed_path)],
            model_prefix=str(output_prefix),
            vocab_size=vocab_size,
            model_type=MODEL_TYPE,
            character_coverage=CHARACTER_COVERAGE,
            byte_fallback=True,
            normalization_rule_name=NORMALIZATION_RULE,
            split_digits=SPLIT_DIGITS,
            input_sentence_size=0,  # 0 = use every line in corpus_path/seed_path, no subsampling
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


def load_held_out_texts(jsonl_path: Path, limit: int) -> List[str]:
    """
    Purpose: Load up to `limit` cleaned document texts from a processed
        split file (split-agnostic: works for val/train/test.jsonl alike),
        for fertility/UNK-rate measurement or any other tokenizer-facing
        use. Applies normalize_for_tokenizer() so the result matches what
        the tokenizer was actually trained on; any code feeding train/val/
        test text to a trained tokenizer should call this rather than
        re-reading jsonl and normalizing ad hoc.
    Parameters:
        jsonl_path: Path to a <lang>/data/processed/<split>/<split>.jsonl file.
        limit: Maximum documents to load.
    Return: List of cleaned document texts.
    """
    texts = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            text = json.loads(line).get("text", "")
            if text:
                texts.append(normalize_for_tokenizer(text))
    return texts


def measure_existing_sweep(repo_root: Path, lang: str, held_out_sample_size: int = HELD_OUT_SAMPLE_SIZE) -> List[FertilityStats]:
    """
    Purpose: Re-measure fertility/UNK-rate for every VOCAB_SWEEP size that
        already has a trained model on disk for one language, without
        retraining anything -- the source of sweep numbers for report
        generation, independent of any prior run's saved report file.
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
