"""
test_eval_reasoning.py (scripts.eval)

Purpose: Tests for the reasoning-eval scoring logic (score_predictions,
normalize_answer, build_paired_qualitative) -- deliberately decoupled from
generation (no real model involved), using canned predictions to isolate
scoring correctness from model quality.

Usage:
    uv run pytest scripts/eval/test_eval_reasoning.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import types

import torch

from scripts.eval.eval_reasoning import GREEDY_TEMPERATURE, build_paired_qualitative, candidate_answers, generate_answer, normalize_answer, predict_all, predict_all_restricted, score_predictions

EXAMPLES = [
    {"prompt": "p1", "answer": " राम", "template_family": "pairwise_symbolic"},
    {"prompt": "p2", "answer": " श्याम", "template_family": "pairwise_symbolic"},
    {"prompt": "p3", "answer": " मोहन", "template_family": "transitive_3"},
    {"prompt": "p4", "answer": "हाँ", "template_family": "pairwise_numeric"},
]


def test_normalize_answer_strips_whitespace_and_trailing_punctuation():
    assert normalize_answer(" राम ") == "राम"
    assert normalize_answer("राम।") == "राम"
    assert normalize_answer("  राम.. ") == "राम"
    assert normalize_answer("राम") == normalize_answer(" राम। ")


def test_score_predictions_all_correct():
    predictions = [ex["answer"] for ex in EXAMPLES]  # exact echo of gold
    result = score_predictions(EXAMPLES, predictions)
    assert result.exact_match == 1.0
    assert result.n_examples == 4
    assert all(v == 1.0 for v in result.per_family.values())


def test_score_predictions_all_wrong():
    predictions = ["गलत"] * len(EXAMPLES)
    result = score_predictions(EXAMPLES, predictions)
    assert result.exact_match == 0.0
    assert all(v == 0.0 for v in result.per_family.values())


def test_score_predictions_mixed_and_whitespace_tolerant():
    predictions = [" राम। ", "गलत", " मोहन", "हाँ।"]  # first/third/fourth correct (with noise), second wrong
    result = score_predictions(EXAMPLES, predictions)
    assert result.exact_match == 0.75
    assert result.per_family["pairwise_symbolic"] == 0.5  # 1 of 2 correct
    assert result.per_family["transitive_3"] == 1.0
    assert result.per_family["pairwise_numeric"] == 1.0


def test_score_predictions_qualitative_sample_respects_n():
    predictions = [ex["answer"] for ex in EXAMPLES]
    result = score_predictions(EXAMPLES, predictions, n_qualitative=2)
    assert len(result.qualitative) == 2
    assert result.qualitative[0]["correct"] is True


def test_score_predictions_length_mismatch_raises():
    try:
        score_predictions(EXAMPLES, ["only one"])
        assert False, "expected an assertion error for mismatched lengths"
    except AssertionError:
        pass


def test_build_paired_qualitative():
    pretrained_preds = ["गलत", "गलत", " मोहन", "गलत"]
    finetuned_preds = [ex["answer"] for ex in EXAMPLES]
    rows = build_paired_qualitative(EXAMPLES, pretrained_preds, finetuned_preds, n=10)
    assert len(rows) == 4
    assert rows[0]["correct_pretrained"] is False
    assert rows[0]["correct_finetuned"] is True
    assert rows[2]["correct_pretrained"] is True  # pretrained happened to get transitive_3 right too
    assert rows[2]["correct_finetuned"] is True


def test_build_paired_qualitative_respects_n():
    preds = [ex["answer"] for ex in EXAMPLES]
    rows = build_paired_qualitative(EXAMPLES, preds, preds, n=1)
    assert len(rows) == 1


# --- generate_answer ----------------------------------------------------

class _RecordingGenerateModel:
    """Stand-in for MonolingualDecoderLM that just records the args
    model.generate() was called with (temperature in particular) and
    returns the prompt unchanged plus one fixed extra token -- enough to
    verify generate_answer's temperature passthrough without needing a real
    trained model."""

    def __init__(self, extra_token_id: int):
        self.extra_token_id = extra_token_id
        self.calls: list[dict] = []
        self.training = False

    def eval(self):
        self.training = False

    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k=None):
        self.calls.append({"max_new_tokens": max_new_tokens, "temperature": temperature})
        extra = torch.full((idx.size(0), max_new_tokens), self.extra_token_id, dtype=torch.long)
        return torch.cat([idx, extra], dim=1)


def test_generate_answer_defaults_to_greedy_temperature():
    tokenizer = _FakeTokenizer(vocab={"p1": 1}, eos=0)
    model = _RecordingGenerateModel(extra_token_id=0)  # emits eos immediately -> empty answer, irrelevant here
    generate_answer(model, tokenizer, "p1", device="cpu", max_new_tokens=4)
    assert model.calls[0]["temperature"] == GREEDY_TEMPERATURE


def test_generate_answer_passes_custom_temperature_through():
    tokenizer = _FakeTokenizer(vocab={"p1": 1}, eos=0)
    model = _RecordingGenerateModel(extra_token_id=0)
    generate_answer(model, tokenizer, "p1", device="cpu", max_new_tokens=4, temperature=0.8)
    assert model.calls[0]["temperature"] == 0.8


# --- predict_all (length-bucketed batching) ------------------------------
# Real eval calls predict_all on thousands of examples, each previously
# costing its own model.generate() call (itself max_new_tokens sequential
# forward passes) -- the dominant remaining cost after batching restricted
# scoring. Grouping examples by their exact tokenized prompt length lets
# many examples share one generate() call with zero padding (every row in a
# bucket has identical real length, so this needs no changes to the model's
# absolute-position-embedding / causal-mask-only attention -- unlike
# variable-length batching, which would need left-padding + a position
# offset this architecture doesn't support).

class _VariableLengthFakeTokenizer:
    """Unlike _FakeTokenizer (always one token per string), this maps each
    string to an explicit id list, so prompts of genuinely different
    lengths can be constructed for testing the length-bucketing logic."""

    def __init__(self, vocab: dict[str, list[int]], eos: int):
        self._vocab = vocab
        self._eos = eos

    def encode(self, text, out_type=int):
        return list(self._vocab[text])

    def decode(self, ids):
        return "".join(str(i) for i in ids)

    def eos_id(self):
        return self._eos


class _RecordingBatchGenerateModel:
    """Records the batch size of every generate() call (to verify bucketing
    actually reduces call count) and deterministically appends one fixed
    'answer' id followed by eos to every row, so per-row correctness
    survives being batched with unrelated rows."""

    def __init__(self, answer_id: int, eos_id: int):
        self.answer_id = answer_id
        self.eos_id = eos_id
        self.batch_sizes: list[int] = []
        self.training = False

    def eval(self):
        self.training = False

    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k=None):
        self.batch_sizes.append(idx.size(0))
        B = idx.size(0)
        extra = torch.full((B, max_new_tokens), self.eos_id, dtype=torch.long)
        extra[:, 0] = self.answer_id
        return torch.cat([idx, extra], dim=1)


def test_predict_all_batches_examples_sharing_prompt_length():
    tokenizer = _VariableLengthFakeTokenizer(vocab={"short_a": [1, 2], "short_b": [1, 3], "long_a": [1, 2, 3, 4]}, eos=0)
    model = _RecordingBatchGenerateModel(answer_id=9, eos_id=0)
    examples = [{"prompt": "short_a"}, {"prompt": "short_b"}, {"prompt": "long_a"}]
    predict_all(model, tokenizer, examples, device="cpu", max_new_tokens=3)
    # the two length-2 prompts batch into one generate() call; the length-4
    # prompt needs its own -- 2 calls total (batch sizes 2 and 1), not 3.
    assert sorted(model.batch_sizes) == [1, 2]


def test_predict_all_returns_correct_per_row_answer_when_batched():
    tokenizer = _VariableLengthFakeTokenizer(vocab={"a": [1, 2], "b": [1, 3]}, eos=0)
    model = _RecordingBatchGenerateModel(answer_id=9, eos_id=0)
    examples = [{"prompt": "a"}, {"prompt": "b"}]
    preds = predict_all(model, tokenizer, examples, device="cpu", max_new_tokens=3)
    assert preds == ["9", "9"]


# --- candidate_answers ------------------------------------------------

def test_candidate_answers_dedupes_and_appends_tie_word():
    ex = {"entities": ["राम", "श्याम", "राम"]}
    assert candidate_answers(ex, tie_word="बराबर") == ["राम", "श्याम", "बराबर"]


def test_candidate_answers_does_not_duplicate_tie_word_already_present():
    ex = {"entities": ["राम", "बराबर"]}
    assert candidate_answers(ex, tie_word="बराबर") == ["राम", "बराबर"]


# --- predict_all_restricted --------------------------------------------
# Uses fake model/tokenizer doubles (no real trained checkpoint needed) so
# the candidate-scoring plumbing is testable in isolation, mirroring how
# score_predictions above is tested with canned predictions and no real
# generation.

class _FakeTokenizer:
    """Word-level stand-in for spm.SentencePieceProcessor: maps each whole
    string to one fixed token id (no real subword splitting) -- enough to
    drive predict_all_restricted's candidate-scoring logic deterministically."""

    def __init__(self, vocab: dict[str, int], eos: int):
        self._vocab = vocab
        self._eos = eos

    def encode(self, text, out_type=int):
        return [self._vocab[text]]

    def decode(self, ids):
        by_id = {v: k for k, v in self._vocab.items()}
        return " ".join(by_id.get(i, f"<{i}>") for i in ids)

    def eos_id(self):
        return self._eos


class _FakeModel:
    """Deterministic stand-in for MonolingualDecoderLM: always assigns the
    highest logit to `preferred_id` at every position, so whichever
    candidate's tokens equal preferred_id should always win the argmax,
    regardless of the other candidates' identities or lengths."""

    def __init__(self, preferred_id: int, vocab_size: int):
        self.preferred_id = preferred_id
        self.vocab_size = vocab_size
        self.training = False
        self.config = types.SimpleNamespace(max_seq_len=64)

    def eval(self):
        self.training = False

    def train(self):
        self.training = True

    def __call__(self, idx: torch.Tensor):
        B, T = idx.shape
        logits = torch.full((B, T, self.vocab_size), -10.0)
        logits[:, :, self.preferred_id] = 10.0
        return logits, {}


def test_predict_all_restricted_picks_highest_scoring_candidate():
    tokenizer = _FakeTokenizer(vocab={"p1": 1, "राम": 5, "श्याम": 6, "हाँ": 7}, eos=0)
    model = _FakeModel(preferred_id=6, vocab_size=10)  # always favors "श्याम"'s id
    examples = [{"prompt": "p1", "entities": ["राम", "श्याम"], "template_family": "x"}]
    preds = predict_all_restricted(model, tokenizer, examples, device="cpu", tie_word="हाँ")
    assert preds == ["श्याम"]


def test_predict_all_restricted_restores_training_mode():
    tokenizer = _FakeTokenizer(vocab={"p1": 1, "राम": 5, "श्याम": 6, "हाँ": 7}, eos=0)
    model = _FakeModel(preferred_id=5, vocab_size=10)
    model.train()
    examples = [{"prompt": "p1", "entities": ["राम", "श्याम"], "template_family": "x"}]
    predict_all_restricted(model, tokenizer, examples, device="cpu", tie_word="हाँ")
    assert model.training is True


def test_predict_all_restricted_runs_with_real_tiny_model():
    from scripts.model.transformer import ModelConfig, MonolingualDecoderLM

    config = ModelConfig(vocab_size=32, max_seq_len=16, d_model=8, n_heads=2, n_layers=1, d_ff=16, dropout=0.0)
    model = MonolingualDecoderLM(config)
    tokenizer = _FakeTokenizer(vocab={"p1": 1, "राम": 5, "श्याम": 6, "हाँ": 7}, eos=0)
    examples = [{"prompt": "p1", "entities": ["राम", "श्याम"], "template_family": "x"}]
    preds = predict_all_restricted(model, tokenizer, examples, device="cpu", tie_word="हाँ")
    assert preds[0] in ("राम", "श्याम", "हाँ")


def test_predict_all_restricted_batches_examples_of_different_prompt_length():
    """Real eval batches many examples with different prompt lengths (hence
    different total sequence lengths) into a handful of padded forward
    calls, rather than one call per (example, candidate) row. This test
    uses a model whose preferred token id at position t is (t % vocab_size)
    -- fully deterministic and position-dependent -- so it can hand-compute
    which candidate must win for each example, and confirms right-padding
    a shorter example next to a longer one in the same batch doesn't
    corrupt either one's score (a bug here would show up as the *wrong*
    example's prediction changing depending on what it's batched with)."""
    from scripts.eval.eval_reasoning import _batch_length_normalized_logprobs

    class _PositionalFakeModel:
        def __init__(self, vocab_size: int):
            self.vocab_size = vocab_size
            self.training = False
            self.config = types.SimpleNamespace(max_seq_len=64)

        def eval(self):
            self.training = False

        def __call__(self, idx: torch.Tensor):
            B, T = idx.shape
            logits = torch.full((B, T, self.vocab_size), -10.0)
            for t in range(T):
                logits[:, t, t % self.vocab_size] = 10.0
            return logits, {}

    vocab_size = 11
    model = _PositionalFakeModel(vocab_size)

    # Row 0: short prompt (len 2), row 1: long prompt (len 5) -- forces padding
    # when batched together. Each candidate is built to exactly match the
    # model's preferred id sequence at its own (prompt-length-dependent)
    # positions, so it should score near 0 log-prob; a mismatched candidate
    # should score very negative.
    short_prompt = [1, 2]
    long_prompt = [1, 2, 3, 4, 5]

    def matching_candidate(prompt_len: int, length: int) -> list[int]:
        return [(prompt_len - 1 + t) % vocab_size for t in range(length)]

    rows = [
        (short_prompt, matching_candidate(len(short_prompt), 2)),  # matches -> high score
        (short_prompt, [9, 9]),  # arbitrary mismatch -> low score
        (long_prompt, matching_candidate(len(long_prompt), 2)),  # matches -> high score
    ]

    scores = _batch_length_normalized_logprobs(model, rows, device="cpu", pad_id=0, max_batch_size=8)

    assert scores[0] > scores[1]  # matching candidate beats mismatched candidate for the same (short) prompt
    assert scores[2] > -1.0  # the long-prompt row's matching candidate is undisturbed by the short row's padding in the same batch
