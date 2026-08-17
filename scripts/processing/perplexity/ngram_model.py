"""
ngram_model.py (scripts.processing.perplexity)

Purpose: A word-level n-gram language model backed by KenLM -- the pure
modeling primitive underneath filter.py's PerplexityFilter, with no I/O or
corpus-loading concerns of its own (those live in filter.py). Split out so
the model is independently testable.

Why KenLM specifically: AI4Bharat's own published methodology for building
Sangraha (the corpus this project already downloads 400M words/language of)
filters Hindi/Nepali/Indic text with exactly this recipe -- normalize
trusted in-language text, train an n-gram model via KenLM (Kneser-Ney
smoothing), threshold by percentile of the trusted distribution (see
IndicLLMSuite, arxiv.org/abs/2403.06350). This replaces an earlier
hand-rolled word-trigram model with ad-hoc "stupid backoff" weights
(Brants et al. 2007) -- a legitimate technique in its own right, but KenLM's
proper Kneser-Ney discounting is the better-established choice once a real
n-gram toolkit is available, and matches the precedent set by the very
corpus half of this project's data already relies on.

Build note: `pip install kenlm` only provides query-time Python bindings --
training (`lmplz`) requires a separate CMake build of the full kenlm source
(github.com/kpu/kenlm), which needs Boost. Built once for this project at
/ssd_scratch/shreyas.deb/kenlm (matching this project's existing convention
of keeping large build/model artifacts on ssd_scratch rather than in the
repo or in an ephemeral tmp dir -- see language_id.py's fastText model for
the same pattern). The bundled PyPI sdist's pre-generated Cython bindings
predate CPython 3.14's C-API changes and fail to build as-is; the bindings
installed here were regenerated from kenlm's own python/kenlm.pyx with a
current Cython before building, which resolved it.

Usage:
    from scripts.processing.perplexity.ngram_model import NgramLanguageModel
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

import kenlm

DEFAULT_NGRAM_ORDER = 5

# Hardcoded to this project's single research node, matching how
# language_id.py hardcodes its /ssd_scratch-symlinked model path -- not
# meant to be portable, just not re-derived from scratch on every run.
KENLM_CLI_DIR = Path("/ssd_scratch/shreyas.deb/kenlm/cli_bin")
LMPLZ_BIN = KENLM_CLI_DIR / "lmplz"
BUILD_BINARY_BIN = KENLM_CLI_DIR / "build_binary"

# Trained models are kept (not auto-deleted) under ssd_scratch rather than a
# tempdir that gets cleaned up on context-manager exit -- KenLM's binary
# format is typically mmap'd, and while POSIX allows reading a deleted-but-
# still-open file, there's no reason to rely on that when the files are a
# few hundred KB to low MB each.
MODEL_OUTPUT_DIR = Path("/ssd_scratch/shreyas.deb/kenlm_models")


class NgramLanguageModel:
    """
    Purpose: A word-level n-gram language model, trained and queried via
        KenLM (Kneser-Ney smoothing). Trained once via fit(), then queried
        many times via perplexity().
    Parameters: N/A (class; see __init__).
    Return: N/A.
    """

    def __init__(self, order: int = DEFAULT_NGRAM_ORDER):
        """
        Purpose: Configure a fresh, untrained model.
        Parameters:
            order: N-gram order to train at (KenLM default recipe, matching
                AI4Bharat's Sangraha methodology, is 5).
        Return: None.
        """
        self.order = order
        self.vocab_size = 0
        self._model: kenlm.Model | None = None
        self.binary_path: Path | None = None

    def fit(self, texts: Iterable[str]) -> None:
        """
        Purpose: Train a KenLM model on a corpus of already-cleaned texts:
            write one document per line to a plain-text corpus file (KenLM
            treats each line as one training sentence, bracketing it with
            its own <s>/</s>), run lmplz to estimate the ARPA model, then
            build_binary to produce the fast-to-query binary format that
            kenlm.Model() loads.
        Parameters:
            texts: Cleaned document texts to train on.
        Return: None (mutates self; also leaves the trained .klm file on
            disk under MODEL_OUTPUT_DIR rather than deleting it).
        """
        MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        vocab: set[str] = set()
        with tempfile.TemporaryDirectory() as tmpdir:
            corpus_path = Path(tmpdir) / "train.txt"
            arpa_path = Path(tmpdir) / "model.arpa"
            with open(corpus_path, "w", encoding="utf-8") as f:
                for text in texts:
                    words = text.split()
                    vocab.update(words)
                    f.write(" ".join(words) + "\n")
            self.vocab_size = len(vocab)

            with open(corpus_path, "rb") as inp, open(arpa_path, "wb") as out:
                subprocess.run(
                    [str(LMPLZ_BIN), "-o", str(self.order), "--discount_fallback"],
                    stdin=inp, stdout=out, stderr=subprocess.PIPE, check=True,
                )

            binary_path = Path(tempfile.mkstemp(suffix=".klm", dir=MODEL_OUTPUT_DIR)[1])
            subprocess.run(
                [str(BUILD_BINARY_BIN), str(arpa_path), str(binary_path)],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True,
            )
        self._model = kenlm.Model(str(binary_path))
        self.binary_path = binary_path

    def save(self, dest_path: Path) -> None:
        """
        Purpose: Copy the trained KenLM binary to a canonical release
            location, so a fitted model can be packaged as a deliverable
            instead of only living under MODEL_OUTPUT_DIR's random
            tmp-named file.
        Parameters:
            dest_path: Destination file path for the .klm binary.
        Return: None.
        """
        if self.binary_path is None:
            raise RuntimeError("Cannot save an unfitted NgramLanguageModel -- call fit() first.")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.binary_path, dest_path)

    def perplexity(self, text: str) -> float:
        """
        Purpose: Score one document's fluency under this model.
        Parameters:
            text: Cleaned document text to score.
        Return: Perplexity (lower = more fluent/predictable under this
            model; higher = more surprising/garbled). inf if the model
            hasn't been fit yet or text is empty.
        """
        if self._model is None or not text:
            return float("inf")
        return self._model.perplexity(" ".join(text.split()))
