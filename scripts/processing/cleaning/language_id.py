"""
language_id.py (scripts.processing.cleaning)

Purpose: Document-level language identification -- the check quality_filters.py's
own module docstring originally noted as *not* wired in (network throttling
made the model download impractical at the time; no longer true on gnode050,
confirmed by this file's model downloading in ~1 second). Every other check
in this package is script-based (Devanagari ratio) or shape-based (list-like,
repeated tokens), none of which can tell Hindi and Nepali apart -- both are
written in the same Devanagari script, so a document that is fluently,
grammatically Hindi passes every one of those checks unchanged. This module
is the one check in the pipeline that actually looks at *which* language a
document is written in, not just whether it looks like prose in some
Devanagari-script language.

Model: Facebook's fastText lid.176.ftz (176-language compressed
identifier, ~938KB, includes "hi" and "ne" as distinct classes -- not a
model trained in-house, since building a reliable LID model from scratch
would need exactly the kind of large labeled multi-language corpus this
project doesn't have). Downloaded on first use to models/lid.176.ftz
(repo-root-relative; that path is a symlink to /ssd_scratch, matching every
other large-file convention in this project -- see .venv at repo root).

NumPy 2.x workaround: fastText 0.9.3's Python wrapper (Model.predict, in the
installed package's FastText.py) calls `np.array(probs, copy=False)`
internally, which raises `ValueError: Unable to avoid copy while creating an
array as requested` under NumPy 2.x's changed copy-on-cast semantics (NumPy
<2 treated copy=False as "copy only if needed"; NumPy >=2 raises instead of
silently copying). Confirmed by reading the installed wrapper source, not
guessed. Rather than pinning NumPy down a major version project-wide for one
dependency's unfixed bug, predict_language() below calls the underlying C++
binding directly (`model.f.predict(...)`), which returns plain Python
(probability, label) tuples with no NumPy involved at all.

Calibration (2026-08-16, see report/phase1 notes): scored full cleaned
documents (post quality_filters.clean_record, same granularity this module
runs at) rather than short hand-picked snippets, since an earlier snippet-
level test gave misleading results. Nepali Wikipedia (n=300): 97.3%
predicted "ne" correctly; all 8 misclassifications were predicted "hi" at
confidence 0.410-0.654 -- short, formulaic geography/technical stub articles
(e.g. Comoros, Eritrea, Albania, Unicode) whose templated structure overlaps
heavily with Hindi Wikipedia's equivalent stubs, not genuine language leaks.
Hindi Wikipedia (n=300): 100% correct, zero predictions below 0.7
confidence. A real leak-detection test (300 genuine Hindi Wikipedia
documents scored against an "is this Nepali" check) caught 100% of them at
the same threshold. A full-corpus scan of 2,000 Nepali manual-source
documents (news, archive.org, government PDFs, Wikipedia) at this threshold
flagged only 2, both garbled OCR gibberish from nrb_nepal misclassified as
Marathi, not a language leak. DEFAULT_REJECT_CONFIDENCE=0.70 sits just above
every observed Nepali false positive and below where genuine leaks and OCR
noise score, so it rejects confident wrong-language predictions without
punishing short, legitimately-Nepali stub articles for reading similarly to
their Hindi counterparts.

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
