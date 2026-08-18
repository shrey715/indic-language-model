"""
language_id.py (scripts.processing.cleaning)

Purpose: Document-level language identification -- the one check in this
package that looks at *which* language a document is written in, not just
whether it looks like prose in some Devanagari-script language. Every other
check here is script-based (Devanagari ratio) or shape-based (list-like,
repeated tokens), none of which can tell Hindi and Nepali apart, since both
are written in the same script and a fluently grammatical Hindi document
passes every one of those checks unchanged.

Model: Facebook's fastText lid.176.ftz (176-language compressed identifier,
~938KB, includes "hi" and "ne" as distinct classes) rather than an in-house
model, since a reliable from-scratch LID model would need a large labeled
multi-language corpus this project doesn't have. Downloaded on first use to
models/lid.176.ftz (symlinked to /ssd_scratch, matching this project's
other large-file convention).

NumPy 2.x workaround: fastText 0.9.3's Python wrapper (Model.predict) calls
`np.array(probs, copy=False)` internally, which raises under NumPy 2.x's
changed copy-on-cast semantics. Rather than pinning NumPy down a major
version for one dependency, predict_language() below calls the underlying
C++ binding directly (`model.f.predict(...)`), which returns plain Python
tuples with no NumPy involved.

Calibration: scored full cleaned documents (post quality_filters.clean_record)
rather than short snippets, since snippet-level scoring gave misleading
results. DEFAULT_REJECT_CONFIDENCE=0.70 sits just above the highest
confidence observed for legitimate same-script false positives (short,
formulaic Nepali stub articles that read similarly to their Hindi
counterparts) and below where genuine language leaks and OCR noise score,
so it rejects confident wrong-language predictions without punishing short
legitimate documents.

Usage:
    from scripts.processing.cleaning.language_id import is_wrong_language
    is_wrong, predicted_lang, confidence = is_wrong_language(text, "nepali")
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import logging
from typing import Any, List, Optional, Tuple

from scripts.common.paths import get_repo_root

logger = logging.getLogger("LanguageID")

MODEL_RELATIVE_PATH = Path("models") / "lid.176.ftz"
MODEL_DOWNLOAD_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"

LANG_TO_FASTTEXT_CODE = {"hindi": "hi", "nepali": "ne"}

# See module docstring's Calibration section for how this was chosen.
DEFAULT_REJECT_CONFIDENCE = 0.70

_model: Optional[Any] = None


def _ensure_model_downloaded(model_path: Path) -> None:
    """
    Purpose: Fetch lid.176.ftz on first use if the symlinked ssd_scratch
        copy isn't there yet, so this module is self-sufficient rather than
        depending on an undocumented manual download step.
    Parameters:
        model_path: Local path the model should exist at (parent directories created if missing).
    Return: None (writes model_path as a side effect if it didn't already exist).
    """
    if model_path.exists():
        return
    import requests

    logger.info(f"Downloading fastText LID model to {model_path}...")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(MODEL_DOWNLOAD_URL, timeout=60)
    resp.raise_for_status()
    model_path.write_bytes(resp.content)
    logger.info(f"Downloaded {len(resp.content):,} bytes.")


def _get_model() -> Any:
    """
    Purpose: Lazily load and cache the fastText LID model as a module-level
        singleton -- loaded once per process regardless of how many
        documents are checked, since load time (not per-call cost) is what
        would otherwise dominate a per-record filtering pass.
    Parameters: None.
    Return: A loaded fasttext model.
    """
    global _model
    if _model is None:
        import fasttext

        # fastText prints a load-time warning to stderr for every model not
        # explicitly of type "supervised" recognized by its own heuristics;
        # lid.176.ftz is such a model but is safe to use for prediction, so
        # this is silenced rather than left to alarm every run.
        fasttext.FastText.eprint = lambda *args, **kwargs: None
        model_path = get_repo_root() / MODEL_RELATIVE_PATH
        _ensure_model_downloaded(model_path)
        _model = fasttext.load_model(str(model_path))
    return _model


def predict_language(text: str, model: Optional[Any] = None, k: int = 1) -> List[Tuple[str, float]]:
    """
    Purpose: Predict the k most likely languages for one document. Calls the
        model's underlying C++ binding directly rather than its Python
        wrapper -- see module docstring's NumPy 2.x workaround section for
        why the wrapper itself is unusable here.
    Parameters:
        text: Document text to classify (any whitespace, including
            newlines, is flattened -- fastText's predict treats embedded
            newlines as example boundaries, not part of one document).
        model: Loaded fasttext model, or None to use the lazily-cached
            singleton (the normal case; passed explicitly only by tests/
            calibration scripts that want to reuse one model across many calls
            without going through the singleton).
        k: Number of top predictions to return.
    Return: List of (language_code, confidence) tuples, most confident
        first. Empty list for empty/whitespace-only text.
    """
    if model is None:
        model = _get_model()
    flat_text = " ".join(text.split())
    if not flat_text:
        return []
    raw_predictions = model.f.predict(flat_text + "\n", k, 0.0, "strict")
    return [(label.replace("__label__", ""), prob) for prob, label in raw_predictions]


def is_wrong_language(
    text: str,
    expected_lang: str,
    model: Optional[Any] = None,
    min_confidence: float = DEFAULT_REJECT_CONFIDENCE,
) -> Tuple[bool, Optional[str], float]:
    """
    Purpose: Decide whether a document is confidently NOT the language it
        was collected as -- the leak-detection check this module exists
        for. Deliberately requires high confidence to reject (see module
        docstring's Calibration section): a low-confidence top prediction
        means the model is unsure, not that the document is wrong-language,
        and short/formulaic legitimate documents in the expected language
        are exactly what score low-confidence here.
    Parameters:
        text: Cleaned document text to check (expected to already be
            normalized/Devanagari-stripped by the earlier quality_filters
            stages -- this module was calibrated on text at that stage, not
            raw input).
        expected_lang: "hindi" or "nepali" -- the language this document
            was collected as.
        model: Loaded fasttext model, or None to use the lazily-cached singleton.
        min_confidence: Minimum top-prediction confidence required to reject.
    Return: (is_wrong_language, predicted_lang_or_None, confidence).
        predicted_lang is None only when text is empty (predict_language
        returned nothing), in which case is_wrong_language is False --
        emptiness is quality_filters' concern (empty_after_clean), not this
        module's.
    """
    expected_code = LANG_TO_FASTTEXT_CODE[expected_lang]
    predictions = predict_language(text, model)
    if not predictions:
        return False, None, 0.0
    predicted_code, confidence = predictions[0]
    is_wrong = predicted_code != expected_code and confidence >= min_confidence
    return is_wrong, predicted_code, confidence
