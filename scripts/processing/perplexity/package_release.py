"""
package_release.py (scripts.processing.perplexity)

Purpose: Package one language's calibrated KenLM perplexity filter into a
clean release directory (<lang>/perplexity_filter/models/final/) --
mirrors scripts/processing/tokenizer/package_release.py's shape (binary
model + a model_card.json + a README.md) for the same reason: the filter
this pipeline actually used to reject documents (docs/directive_phase1.md
section 4, filter 3) otherwise only ever exists as an untracked, randomly-
named temp file under NgramLanguageModel.MODEL_OUTPUT_DIR
(/ssd_scratch/.../kenlm_models/), rebuilt from scratch and discarded every
time build_calibrated_filter() is called, with no durable artifact to
point to as a deliverable.

Usage:
    uv run scripts/processing/perplexity/package_release.py --lang hindi
    uv run scripts/processing/perplexity/package_release.py --lang hindi nepali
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


def package_language(repo_root: Path, lang: str) -> None:
    """
    Purpose: Fit a fresh calibrated PerplexityFilter for one language and
        package it into a release directory.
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
        "packaged_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(release_dir / "filter_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    readme = f"""\
# {lang.capitalize()} Perplexity Filter

Self-trained KenLM {filt.model.order}-gram (Kneser-Ney) language model, trained and
calibrated on this project's own trusted {lang.capitalize()} prose sources
(`{sorted(TRUSTED_PROSE_SOURCES)}`) -- the fluency gate used as filter 3 of the
Phase 1 cleaning pipeline (`docs/directive_phase1.md` section 4), applied
after quality/structural filtering and dedup, before the final train/val/test
split. Matches AI4Bharat's own published Sangraha filtering methodology.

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

    print(f"[{lang.upper()}] Packaged to {release_dir}")
    print(f"  threshold={filt.threshold:.2f} vocab_size={filt.model.vocab_size:,}")


def main() -> None:
    """
    Purpose: CLI entry point -- packages the calibrated perplexity filter
        release for one or more languages.
    Parameters: None (arguments are read from sys.argv via argparse).
    Return: None.
    """
    parser = argparse.ArgumentParser(description="Package the calibrated perplexity filter into a release directory.")
    parser.add_argument("--lang", nargs="+", choices=["hindi", "nepali"], default=["hindi", "nepali"])
    args = parser.parse_args()

    repo_root = get_repo_root()
    for lang in args.lang:
        package_language(repo_root, lang)


if __name__ == "__main__":
    main()
