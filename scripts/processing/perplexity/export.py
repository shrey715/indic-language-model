"""
export.py (scripts.processing.perplexity)

Purpose: Export one language's calibrated KenLM perplexity filter to a
clean, durable directory (<lang>/perplexity_filter/models/final/) -- the
filter actually used to reject documents during cleaning (filter 3 of the
Phase 1 pipeline, after quality/structural filtering and dedup) otherwise
only ever exists as an untracked, randomly-named temp file under
NgramLanguageModel.MODEL_OUTPUT_DIR (/ssd_scratch/.../kenlm_models/),
rebuilt from scratch and discarded every time build_calibrated_filter() is
called, with no durable artifact to point to as a deliverable. Unlike the
tokenizer (all six swept sizes are small enough to commit directly, see
scripts/processing/tokenizer/train.py), there's only ever one calibrated
filter per language -- no sweep to pick from -- so exporting it here is the
only way it persists at all.

Usage:
    uv run scripts/processing/perplexity/export.py --lang hindi
    uv run scripts/processing/perplexity/export.py --lang hindi nepali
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
from datetime import datetime, timezone

from scripts.common.paths import get_repo_root
from scripts.processing.perplexity.filter import (
    DEFAULT_CALIBRATION_WORD_CAP,
    DEFAULT_REJECT_PERCENTILE,
    DEFAULT_TRAIN_WORD_CAP,
    TRUSTED_PROSE_SOURCES,
    build_calibrated_filter,
)


def export_language(repo_root: Path, lang: str) -> None:
    """
    Purpose: Fit a fresh calibrated PerplexityFilter for one language and
        export it to a durable directory.
    Parameters:
        repo_root: Repository root path.
        lang: Language name ("hindi" or "nepali").
    Return: None (writes <lang>/perplexity_filter/models/final/*).
    """
    print(f"[{lang.upper()}] Fitting calibrated perplexity filter...")
    filt = build_calibrated_filter(lang, repo_root)

    release_dir = repo_root / lang / "perplexity_filter" / "models" / "final"
    release_dir.mkdir(parents=True, exist_ok=True)
    filt.save(release_dir / "perplexity_filter.klm")

    config = {
        "language": lang,
        "model_type": "kenlm_ngram",
        "ngram_order": filt.model.order,
        "vocab_size": filt.model.vocab_size,
        "reject_percentile": filt.reject_percentile,
        "reject_threshold_perplexity": filt.threshold,
        "train_word_cap": DEFAULT_TRAIN_WORD_CAP,
        "calibration_word_cap": DEFAULT_CALIBRATION_WORD_CAP,
        "trusted_prose_sources": sorted(TRUSTED_PROSE_SOURCES),
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(release_dir / "filter_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    readme = f"""\
# {lang.capitalize()} Perplexity Filter

Self-trained KenLM {filt.model.order}-gram (Kneser-Ney) language model, trained and
calibrated on this project's own trusted {lang.capitalize()} prose sources
(`{sorted(TRUSTED_PROSE_SOURCES)}`) -- the fluency gate used as filter 3 of the
Phase 1 cleaning pipeline, applied after quality/structural filtering and
dedup, before the final train/val/test split. Matches AI4Bharat's own
published Sangraha filtering methodology.

## Files

- `perplexity_filter.klm` -- KenLM binary language model.
- `filter_config.json` -- Model card: n-gram order, calibration threshold
  (perplexity value at the {DEFAULT_REJECT_PERCENTILE:.0f}th percentile of the trusted
  calibration set), training/calibration word caps, and the trusted source
  list used for both.

## Usage

```python
import kenlm
model = kenlm.Model("perplexity_filter.klm")
score = model.perplexity(text)  # lower = more fluent/predictable
# reject if score > filter_config.json's "reject_threshold_perplexity"
```

## Calibration

- Rejection threshold: **{filt.threshold:.2f}** perplexity (the {DEFAULT_REJECT_PERCENTILE:.0f}th
  percentile of the trusted calibration set's own perplexity distribution --
  not an arbitrary cutoff; see `scripts/processing/perplexity/filter.py`'s
  module docstring for why calibration is percentile-based).
- Vocab size (training corpus): **{filt.model.vocab_size:,}** unique words.
"""
    with open(release_dir / "README.md", "w", encoding="utf-8") as f:
        f.write(readme)

    print(f"[{lang.upper()}] Exported to {release_dir}")
    print(f"  threshold={filt.threshold:.2f} vocab_size={filt.model.vocab_size:,}")


def main() -> None:
    """
    Purpose: CLI entry point -- exports the calibrated perplexity filter
        for one or more languages.
    Parameters: None (arguments are read from sys.argv via argparse).
    Return: None.
    """
    parser = argparse.ArgumentParser(description="Export the calibrated perplexity filter to <lang>/perplexity_filter/models/final/.")
    parser.add_argument("--lang", nargs="+", choices=["hindi", "nepali"], default=["hindi", "nepali"])
    args = parser.parse_args()

    repo_root = get_repo_root()
    for lang in args.lang:
        export_language(repo_root, lang)


if __name__ == "__main__":
    main()
