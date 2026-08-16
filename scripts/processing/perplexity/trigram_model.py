"""
trigram_model.py (scripts.processing.perplexity)

Purpose: A minimal, from-scratch word-trigram language model scored with
stupid backoff -- the pure modeling primitive underneath filter.py's
PerplexityFilter, with no I/O or corpus-loading concerns of its own (those
live in filter.py). Split out so the model is independently testable.

Why a from-scratch trigram model instead of a pretrained one: fastText LID
was already ruled out earlier in this pipeline for the same reason
(scripts/processing/cleaning/quality_filters.py's Language-ID note) -- this
network has heavily throttled bulk downloads all week, and a pretrained
perplexity model (even a small one) is the same problem again. A word-
trigram model trained in-process on a bounded sample of this project's own
cleanest source (Wikipedia -- proofread, structurally prose, already in the
corpus) needs no download and trains in seconds.

Smoothing choice matters more than it looks: an earlier version of this
module used plain Laplace (add-k) smoothing, calibrated on held-out
Wikipedia text, then applied to news articles -- and rejected ~72% of a
professionally-edited news source (Setopati) at the 99th-percentile
threshold, verified by hand to be genuinely fluent prose, not garbled text.
Add-k smoothing with a ~300k-word vocabulary makes any trigram not seen
verbatim in training collapse toward a near-uniform floor probability, so
the score ends up measuring vocabulary/register overlap with Wikipedia
specifically (encyclopedic prose) rather than fluency in general -- Wikipedia
and news naturally use different phrasing even when both are perfectly
fluent. Stupid backoff (Brants et al. 2007: use the trigram count when
present, otherwise fall back to a discounted bigram or unigram estimate)
fixes this by degrading gracefully on unseen phrasing instead of collapsing
it all to the same floor -- news text sharing Wikipedia's common bigrams and
words (which most fluent text does, regardless of register) still scores
well even when its exact trigrams differ. It doesn't produce a normalized
probability distribution, but that's fine here: the filter only needs a
signal that's monotonic in fluency, not a calibrated probability.

Usage:
    from scripts.processing.perplexity.trigram_model import WordTrigramModel
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, List

SENTENCE_START = "<s>"
SENTENCE_END = "</s>"
DEFAULT_BACKOFF_WEIGHT = 0.4  # standard stupid-backoff discount (Brants et al. 2007)
MIN_PROB_FLOOR = 1e-12  # guards log(0) for a word never seen anywhere in training


def _tokenize(text: str) -> List[str]:
    """
    Purpose: Tokenize one cleaned document into the padded word sequence the
        trigram model trains and scores on.
    Parameters:
        text: Cleaned document text.
    Return: Words bracketed with two start-of-sequence tokens and one end-of-sequence token.
    """
    return [SENTENCE_START, SENTENCE_START] + text.split() + [SENTENCE_END]


class WordTrigramModel:
    """
    Purpose: A minimal word-trigram language model scored with stupid
        backoff (Brants et al. 2007) -- just enough machinery to score
        perplexity, not a general LM toolkit. Trained once via fit(), then
        queried many times via perplexity(); see module docstring for why
        stupid backoff specifically (robustness to register/vocabulary
        shift away from the Wikipedia training domain) and why the model is
        trained in-process rather than downloaded.
    Parameters: N/A (class; see __init__).
    Return: N/A.
    """

    def __init__(self, backoff_weight: float = DEFAULT_BACKOFF_WEIGHT):
        """
        Purpose: Configure a fresh, untrained model.
        Parameters:
            backoff_weight: Discount applied each time scoring falls back to a lower-order n-gram.
        Return: None.
        """
        self.backoff_weight = backoff_weight
        self.unigram_counts: Counter = Counter()
        self.bigram_counts: Counter = Counter()
        self.trigram_counts: Counter = Counter()
        self.total_unigrams = 0

    def fit(self, texts: Iterable[str]) -> None:
        """
        Purpose: Accumulate unigram/bigram/trigram counts from a corpus of
            already-cleaned training texts.
        Parameters:
            texts: Cleaned document texts to train on.
        Return: None (mutates self).
        """
        for text in texts:
            tokens = _tokenize(text)
            for i, tok in enumerate(tokens):
                self.unigram_counts[tok] += 1
                self.total_unigrams += 1
                if i >= 1:
                    self.bigram_counts[(tokens[i - 1], tokens[i])] += 1
                if i >= 2:
                    self.trigram_counts[(tokens[i - 2], tokens[i - 1], tokens[i])] += 1

    def _stupid_backoff_prob(self, w1: str, w2: str, w3: str) -> float:
        """
        Purpose: Estimate P(w3 | w1, w2) via stupid backoff: use the
            trigram's relative frequency if it was seen in training,
            otherwise discount and fall back to the bigram estimate
            P(w3 | w2), otherwise discount again and fall back to the
            unigram frequency P(w3). This degrades gracefully on
            out-of-domain phrasing instead of collapsing straight to a
            near-uniform floor the way additive smoothing does over a large
            vocabulary (see module docstring for the real-data comparison).
        Parameters:
            w1: First word of the trigram context.
            w2: Second word of the trigram context (also the bigram context for backoff).
            w3: Word being scored.
        Return: An unnormalized but fluency-monotonic probability estimate (not guaranteed to sum to 1 across w3).
        """
        trigram_count = self.trigram_counts.get((w1, w2, w3), 0)
        context_count = self.bigram_counts.get((w1, w2), 0)
        if trigram_count > 0 and context_count > 0:
            return trigram_count / context_count

        bigram_count = self.bigram_counts.get((w2, w3), 0)
        unigram_context_count = self.unigram_counts.get(w2, 0)
        if bigram_count > 0 and unigram_context_count > 0:
            return self.backoff_weight * (bigram_count / unigram_context_count)

        unigram_count = self.unigram_counts.get(w3, 0)
        if unigram_count > 0 and self.total_unigrams > 0:
            return (self.backoff_weight ** 2) * (unigram_count / self.total_unigrams)

        return (self.backoff_weight ** 3) / max(self.total_unigrams, 1)

    def perplexity(self, text: str) -> float:
        """
        Purpose: Score one document's fluency under this model: the
            exponentiated average negative log-probability per trigram
            (standard perplexity definition), using stupid-backoff
            estimates in place of a smoothed joint probability.
        Parameters:
            text: Cleaned document text to score.
        Return: Perplexity (lower = more fluent/predictable under this model; higher = more surprising/garbled).
        """
        tokens = _tokenize(text)
        total_log_prob = 0.0
        n = 0
        for i in range(2, len(tokens)):
            prob = self._stupid_backoff_prob(tokens[i - 2], tokens[i - 1], tokens[i])
            total_log_prob += math.log(max(prob, MIN_PROB_FLOOR))
            n += 1
        if n == 0:
            return float("inf")
        return math.exp(-total_log_prob / n)
