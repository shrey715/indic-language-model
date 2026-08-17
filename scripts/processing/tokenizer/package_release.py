"""
package_release.py (scripts.processing.tokenizer)

Purpose: Package one language's chosen tokenizer into a clean release
directory (<lang>/tokenizer/models/final/), industry-convention style --
canonically-named model files, a tokenizer_config.json model card (vocab,
special tokens, training corpus stats, measured benchmark numbers), and a
README.md -- rather than leaving the six swept .model/.vocab pairs as the
only artifact and expecting a reader to know which one is "the" tokenizer.
Mirrors the shape of a HuggingFace tokenizer release directory
(tokenizer_config.json + vocab files + a model card), adapted for a
SentencePiece BPE model instead of HF's tokenizers library.

Chosen vocab size: passed explicitly via --vocab-size, not auto-selected.
Lower fertility keeps improving across the full swept range with no knee
reached (see report/phase1/tokenizer_sweep.md), so picking on fertility
alone always favors the largest size -- but the model this tokenizer feeds
is a 25M-parameter model, where the embedding table (vocab_size x
hidden_dim) is a direct, non-trivial slice of that budget. The actual
choice is made in the report, weighing fertility/compression against
embedding-parameter cost, not asserted by this script.

Usage:
    uv run scripts/processing/tokenizer/package_release.py --lang hindi --vocab-size 16000
    uv run scripts/processing/tokenizer/package_release.py --lang hindi nepali --vocab-size 24000
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import argparse
import json
import shutil
from datetime import datetime, timezone

import sentencepiece as spm

from scripts.common.paths import get_repo_root
from scripts.processing.tokenizer.train import VOCAB_SWEEP, measure_fertility


def package_language(repo_root: Path, lang: str, chosen_vocab: int) -> None:
    """
    Purpose: Build the release directory for one language's chosen tokenizer.
    Parameters:
        lang: Language name ("hindi" or "nepali").
        repo_root: Repository root path.
        chosen_vocab: Vocab size to package, from --vocab-size.
    Return: None (writes <lang>/tokenizer/models/final/*).
    """
    models_dir = repo_root / lang / "tokenizer" / "models"
    trained_sizes = [v for v in VOCAB_SWEEP if (models_dir / f"{lang}_bpe_{v}.model").exists()]
    if not trained_sizes:
        print(f"[{lang.upper()}] No trained tokenizers found under {models_dir} -- run the sweep first. Skipping.")
        return
    if chosen_vocab not in trained_sizes:
        print(f"[{lang.upper()}] vocab_size={chosen_vocab:,} was not trained (have {trained_sizes}). Skipping.")
        return
    source_prefix = models_dir / f"{lang}_bpe_{chosen_vocab}"

    val_path = repo_root / lang / "data" / "processed" / "val" / "val.jsonl"
    held_out_texts = []
    with open(val_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 20_000:
                break
            line = line.strip()
            if not line:
                continue
            text = json.loads(line).get("text", "")
            if text:
                held_out_texts.append(text)

    stats = measure_fertility(source_prefix.with_suffix(".model"), held_out_texts)
    sample_bytes = sum(len(t.encode("utf-8")) for t in held_out_texts)
    sample_chars = sum(len(t) for t in held_out_texts)

    pipeline_stats_path = repo_root / lang / "data" / "processed" / "pipeline_stats.json"
    pipeline_stats = json.load(open(pipeline_stats_path)) if pipeline_stats_path.exists() else {}
    by_prov = pipeline_stats.get("by_provenance", {})
    manual_words = by_prov.get("manual", {}).get("words_kept", 0)
    downloaded_words = by_prov.get("downloaded", {}).get("words_kept", 0)
    total_words = manual_words + downloaded_words

    sp = spm.SentencePieceProcessor(model_file=str(source_prefix.with_suffix(".model")))

    release_dir = models_dir / "final"
    release_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_prefix.with_suffix(".model"), release_dir / "tokenizer.model")
    shutil.copy2(source_prefix.with_suffix(".vocab"), release_dir / "tokenizer.vocab")

    config = {
        "language": lang,
        "model_type": "bpe",
        "vocab_size": stats.vocab_size,
        "character_coverage": 0.9995,
        "byte_fallback": True,
        "normalization": "identity (corpus pre-normalized to Unicode NFC upstream)",
        "special_tokens": {
            "unk_id": sp.unk_id(), "unk_piece": sp.id_to_piece(sp.unk_id()),
            "bos_id": sp.bos_id(), "bos_piece": sp.id_to_piece(sp.bos_id()) if sp.bos_id() >= 0 else None,
            "eos_id": sp.eos_id(), "eos_piece": sp.id_to_piece(sp.eos_id()) if sp.eos_id() >= 0 else None,
            "pad_id": sp.pad_id(), "pad_piece": sp.id_to_piece(sp.pad_id()) if sp.pad_id() >= 0 else None,
        },
        "trained_on": {
            "corpus": f"{lang}/data/processed/train/train.jsonl",
            "kept_words_total": total_words,
            "kept_words_manual": manual_words,
            "kept_words_downloaded": downloaded_words,
            "manual_fraction": manual_words / total_words if total_words else None,
        },
        "benchmark": {
            "held_out_split": f"{lang}/data/processed/val/val.jsonl",
            "held_out_documents": len(held_out_texts),
            "held_out_words": stats.words,
            "held_out_tokens": stats.tokens,
            "fertility_tokens_per_word": stats.fertility,
            "unk_rate": stats.unk_rate,
            "byte_fallback_rate": stats.byte_fallback_rate,
            "chars_per_token": sample_chars / stats.tokens if stats.tokens else None,
            "compression_bytes_per_token": sample_bytes / stats.tokens if stats.tokens else None,
        },
        "vocab_sweep_sizes_evaluated": trained_sizes,
        "chosen_vocab_size": chosen_vocab,
        "chosen_vocab_rationale": (
            "Chosen from the shared cross-language sweep balancing fertility/compression "
            "against embedding-parameter cost for this project's 25M-parameter model, where "
            "the vocab_size x hidden_dim embedding table is a direct slice of the total "
            "parameter budget -- fertility alone keeps improving at every larger size with no "
            "knee reached, so it cannot be the only criterion. See report/phase1/data_pipeline.tex "
            "for the full reasoning and report/phase1/tokenizer_sweep.md for the fertility curve."
        ),
        "packaged_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(release_dir / "tokenizer_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    readme = f"""\
# {lang.capitalize()} Tokenizer

From-scratch BPE tokenizer trained on this project's own {lang.capitalize()} pretraining
corpus (`{lang}/data/processed/train/train.jsonl`) -- no pretrained vocabulary reused,
per `docs/directive_phase1.md` section 1. Trained independently of the other
language's tokenizer: no shared data, vocabulary, or weights.

## Files

- `tokenizer.model` -- SentencePiece BPE model (binary).
- `tokenizer.vocab` -- Plain-text piece list, for inspection.
- `tokenizer_config.json` -- Full model card: vocab size, special tokens,
  training-corpus provenance, and measured benchmark numbers (fertility,
  UNK rate, byte-fallback rate, compression ratio) on a held-out split.

## Usage

```python
import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file="tokenizer.model")
ids = sp.encode("आपका स्वागत है", out_type=int)
pieces = sp.encode("आपका स्वागत है", out_type=str)
text = sp.decode(ids)
```

## Chosen configuration

- Vocab size: **{chosen_vocab:,}** (of {trained_sizes} evaluated -- chosen for
  this project's 25M-parameter model, weighing fertility/compression against
  embedding-table parameter cost; see `report/phase1/data_pipeline.tex` for
  the full reasoning, `report/phase1/tokenizer_sweep.md` for the fertility
  sweep, and `notebooks/03_tokenizer_stats.ipynb` for the complete benchmark,
  including akshara/syllable-integrity analysis and throughput).
- Fertility: **{stats.fertility:.3f}** tokens/word on held-out text.
- UNK rate: **{stats.unk_rate:.4%}** (byte-fallback rate: {stats.byte_fallback_rate:.4%}).
"""
    with open(release_dir / "README.md", "w", encoding="utf-8") as f:
        f.write(readme)

    print(f"[{lang.upper()}] Packaged vocab={chosen_vocab:,} to {release_dir}")
    print(f"  fertility={stats.fertility:.3f} unk_rate={stats.unk_rate:.4%} "
          f"byte_fallback_rate={stats.byte_fallback_rate:.4%}")


def main() -> None:
    """
    Purpose: CLI entry point -- packages the chosen tokenizer release for
        one or more languages.
    Parameters: None (arguments are read from sys.argv via argparse).
    Return: None.
    """
    parser = argparse.ArgumentParser(description="Package the chosen tokenizer into an industry-style release directory.")
    parser.add_argument("--lang", nargs="+", choices=["hindi", "nepali"], default=["hindi", "nepali"])
    parser.add_argument("--vocab-size", type=int, required=True, help="Vocab size to package (must have been trained by the sweep).")
    args = parser.parse_args()

    repo_root = get_repo_root()
    for lang in args.lang:
        package_language(repo_root, lang, args.vocab_size)


if __name__ == "__main__":
    main()
