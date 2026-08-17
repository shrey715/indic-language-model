"""
filter.py (scripts.processing.perplexity)

Purpose: Final fluency gate for the Phase 1 corpus pipeline, run after
scripts/processing/cleaning/quality_filters.clean_record (docs/directive_phase1.md
section 4). Scores each cleaned document against ngram_model.NgramLanguageModel
(KenLM, Kneser-Ney smoothing) and rejects documents whose perplexity is an
outlier relative to known-good text -- catching garbled OCR, boilerplate,
and other degenerate-but-technically-Devanagari content that passes every
character-level and structural check in quality_filters.py but still
doesn't read as fluent prose. See ngram_model.py's module docstring for the
modeling choices (KenLM, matching AI4Bharat's own Sangraha methodology).

Calibration, not a magic threshold: raw perplexity magnitude depends on
training-sample size and smoothing, so a fixed cutoff picked by eye would be
arbitrary and wouldn't transfer across languages or corpus revisions.
Instead, PerplexityFilter.fit() scores a held-out slice of the same
known-good text (TRUSTED_PROSE_SOURCES -- Wikipedia plus this project's
vetted news/government-press-release publishers, see that constant's
docstring) the model was trained on, and sets the rejection threshold at a
high percentile (default: 99th) of that in-domain distribution -- so
"reject" means "measurably less fluent than the sources this project
already trusts," not an unexplained number.

Calibrating on Sangraha instead (this language's "downloaded" provenance)
was tried 2026-08-16 -- IndicLLMSuite's own large, independently-curated
web corpus, so "reject" would measure distance from an external quality
bar rather than from hand-picked publishers. Reverted the same day, on the
user's explicit request pending their own research into the tradeoff: a
real funnel run showed it's a much stricter reference for anything
register-different from Sangraha's contemporary web/news-dominated
distribution -- wiktionary (88.5% rejected), archive_org_dli (87.5%),
archive_org_broad (69.1%), and wikibooks (62.7%) all scored as fluency
outliers despite being genuine, legitimate Nepali text, simply because
dictionary entries / older book prose / instructional text read very
differently from Sangraha's dominant register. Worth reconsidering once
that tradeoff is settled.

Usage:
    uv run scripts/processing/perplexity/filter.py --lang nepali
    python -c "from scripts.processing.perplexity.filter import PerplexityFilter"
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import argparse
import hashlib
from collections import Counter
from typing import Iterable, List, Tuple

from scripts.common.paths import get_repo_root
from scripts.processing.common.records import iter_manual
from scripts.processing.cleaning.quality_filters import clean_record
from scripts.processing.perplexity.ngram_model import DEFAULT_NGRAM_ORDER, NgramLanguageModel

DEFAULT_REJECT_PERCENTILE = 99.0
DEFAULT_TRAIN_WORD_CAP = 3_000_000
DEFAULT_CALIBRATION_WORD_CAP = 500_000

# Manual sources treated as text-native prose and used as the fluency
# reference pool (training + calibration) -- Wikipedia plus this project's
# vetted news/government-press-release publishers (scripts/collection/news/),
# all editorially controlled, professionally published, native-HTML text
# (trafilatura-extracted, not PDF/OCR-derived). This project no longer
# collects any PDF/OCR-derived sources at all (that pipeline was removed
# 2026-08-16 -- OCR output was too artifact-heavy), but the principle still
# applies to any future PDF/OCR source: it would need excluding here even
# under the same "manual" provenance tag, since extraction/OCR noise is
# exactly the risk this filter targets, and including it in the reference
# distribution would be circular -- calibrating "what counts as fluent"
# partly against the documents being screened for fluency. Wiktionary/
# Wikibooks are excluded for a different reason:
# dictionary entries and instructional text aren't narrative prose in the
# same sense as news/encyclopedia articles, so mixing them in would skew
# calibration toward a register this filter isn't meant to model, not
# because of any extraction-quality concern. An earlier Wikipedia-only
# version of this pool rejected ~72% of a professionally-edited news source
# at the calibrated threshold (verified by hand to be genuinely fluent
# text) because encyclopedic and news register don't fully overlap; adding
# the news sources here fixed that without reopening the circularity
# problem, since both remain independent of the PDF/OCR pipeline. Extend
# this set if a new non-PDF, narrative-prose manual source is added.
TRUSTED_PROSE_SOURCES = {
    "wikipedia",
    "onlinekhabar",
    "setopati",
    "ekantipur",
    "khabarhub",
    "annapurnapost",
    "mofa_nepal",
    "abplive_hindi",
    "livehindustan",
    "prabhatkhabar",
    "ratopati",
}


class PerplexityFilter:
    """
    Purpose: Wraps NgramLanguageModel with data-driven threshold calibration
        (see module docstring) so callers get a simple accept/reject
        decision instead of having to interpret raw perplexity numbers.
    Parameters: N/A (class; see __init__).
    Return: N/A.
    """

    def __init__(self, order: int = DEFAULT_NGRAM_ORDER, reject_percentile: float = DEFAULT_REJECT_PERCENTILE):
        """
        Purpose: Configure an unfitted filter.
        Parameters:
            order: N-gram order, passed through to NgramLanguageModel.
            reject_percentile: Percentile of the calibration set's perplexity distribution used as the rejection threshold.
        Return: None.
        """
        self.model = NgramLanguageModel(order=order)
        self.reject_percentile = reject_percentile
        self.threshold: float = float("inf")

    def fit(self, train_texts: Iterable[str], calibration_texts: Iterable[str]) -> None:
        """
        Purpose: Train the underlying model on train_texts, then set
            self.threshold from calibration_texts' perplexity distribution
            -- a held-out slice of the same known-good source, not the
            training texts themselves, so the threshold reflects genuine
            in-domain variation rather than the model memorizing its own
            training data.
        Parameters:
            train_texts: Cleaned, known-good documents to train the trigram model on.
            calibration_texts: Cleaned, known-good documents (disjoint from train_texts) to calibrate the rejection threshold on.
        Return: None (mutates self).
        """
        self.model.fit(train_texts)
        scores = sorted(self.model.perplexity(t) for t in calibration_texts if t)
        if not scores:
            self.threshold = float("inf")
            return
        idx = min(int(len(scores) * self.reject_percentile / 100), len(scores) - 1)
        self.threshold = scores[idx]

    def save(self, dest_path: Path) -> None:
        """
        Purpose: Persist the fitted model's binary to dest_path. Calibration
            state (threshold, reject_percentile, order) is not part of the
            binary -- callers packaging a release should also record those
            separately (see package_release.py's model card).
        Parameters:
            dest_path: Destination file path for the .klm binary.
        Return: None.
        """
        self.model.save(dest_path)

    def is_high_perplexity(self, text: str) -> Tuple[bool, float]:
        """
        Purpose: Score one document and decide whether it's a fluency
            outlier relative to the calibration distribution.
        Parameters:
            text: Cleaned document text to check.
        Return: (is_high_perplexity, perplexity_score).
        """
        score = self.model.perplexity(text)
        return score > self.threshold, score


def build_calibrated_filter(
    lang: str,
    repo_root,
    train_word_cap: int = DEFAULT_TRAIN_WORD_CAP,
    calibration_word_cap: int = DEFAULT_CALIBRATION_WORD_CAP,
    order: int = DEFAULT_NGRAM_ORDER,
    reject_percentile: float = DEFAULT_REJECT_PERCENTILE,
) -> PerplexityFilter:
    """
    Purpose: Build and fit a PerplexityFilter for one language using its
        TRUSTED_PROSE_SOURCES manual text as both training and calibration
        data (see that constant's docstring for source selection and why
        PDF/OCR sources are excluded). Bounded by word count (not document
        count) so training cost stays predictable regardless of corpus
        size. Records are deterministically shuffled (hash of text, not
        random.shuffle, so a rerun is reproducible) before the train/
        calibration split so both splits draw proportionally from every
        trusted source rather than train exhausting one source's records
        before calibration ever sees them.
    Parameters:
        lang: Language name ("hindi" or "nepali").
        repo_root: Repository root path.
        train_word_cap: Stop accumulating training text after roughly this many words.
        calibration_word_cap: Stop accumulating calibration text (from the shuffled order immediately following the training slice) after roughly this many words.
        order: Passed through to PerplexityFilter.
        reject_percentile: Passed through to PerplexityFilter.
    Return: A fitted PerplexityFilter.
    """
    candidates: List[Tuple[str, int]] = []
    for record in iter_manual(lang, repo_root):
        if record.source not in TRUSTED_PROSE_SOURCES:
            continue
        cleaned, _ = clean_record(record)
        if cleaned is None:
            continue
        candidates.append((cleaned.text, cleaned.word_count))

    candidates.sort(key=lambda pair: hashlib.md5(pair[0].encode("utf-8")).hexdigest())

    train_texts: List[str] = []
    calibration_texts: List[str] = []
    train_words = 0
    calibration_words = 0
    for text, word_count in candidates:
        if train_words < train_word_cap:
            train_texts.append(text)
            train_words += word_count
        elif calibration_words < calibration_word_cap:
            calibration_texts.append(text)
            calibration_words += word_count
        else:
            break

    filt = PerplexityFilter(order=order, reject_percentile=reject_percentile)
    filt.fit(train_texts, calibration_texts)
    return filt


def main() -> None:
    """
    Purpose: CLI entry point -- fits a PerplexityFilter for one language on
        its TRUSTED_PROSE_SOURCES text, then reports the rejection funnel
        over that language's remaining manual sources (currently the
        government-PDF sources), without writing any output. A useful
        sanity check: PDF/OCR-derived content is the one pool this filter
        was never trained or calibrated on, so its rejection rate here is a
        genuine held-out signal, not the source evaluating on its own
        training data.
    Parameters: None (arguments are read from sys.argv via argparse).
    Return: None.
    """
    parser = argparse.ArgumentParser(
        description="Report perplexity-filter funnel stats for a language's non-trusted (PDF/OCR) manual sources (no writes)."
    )
    parser.add_argument("--lang", required=True, choices=["hindi", "nepali"])
    parser.add_argument("--reject-percentile", type=float, default=DEFAULT_REJECT_PERCENTILE)
    args = parser.parse_args()

    repo_root = get_repo_root()
    print(f"[{args.lang.upper()}] Fitting perplexity filter on {sorted(TRUSTED_PROSE_SOURCES)}...")
    filt = build_calibrated_filter(args.lang, repo_root, reject_percentile=args.reject_percentile)
    print(f"  trained on {filt.model.vocab_size:,} vocab items | threshold (p{args.reject_percentile}) = {filt.threshold:.1f}")

    seen = 0
    rejected = 0
    by_source = Counter()
    rejected_by_source = Counter()
    for record in iter_manual(args.lang, repo_root):
        if record.source in TRUSTED_PROSE_SOURCES:
            continue
        cleaned, reason = clean_record(record)
        if cleaned is None:
            continue
        seen += 1
        by_source[record.source] += 1
        is_high, score = filt.is_high_perplexity(cleaned.text)
        if is_high:
            rejected += 1
            rejected_by_source[record.source] += 1

    print(f"\n[{args.lang.upper()}] perplexity funnel over {seen:,} non-trusted manual records:")
    print(f"  rejected: {rejected:,} ({rejected / seen:.1%})" if seen else "  rejected: 0")
    for source, total in by_source.most_common():
        print(f"    {source:<20} {rejected_by_source[source]:>6,} / {total:>6,} rejected")


if __name__ == "__main__":
    main()
