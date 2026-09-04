"""
eval_reasoning.py (scripts.eval)

Purpose: Exact-match reasoning-quality evaluation -- greedy-generate a short
answer for each synthetic reasoning example's prompt and score it against
the known ground-truth answer (see scripts/processing/synthetic/generate_reasoning.py).
Scoring logic (score_predictions) is factored out from generation
(predict_all) specifically so it's testable with canned predictions and no
real model -- see test_eval_reasoning.py.

Usage:
    from scripts.eval.eval_reasoning import evaluate_reasoning, load_reasoning_examples
    examples = load_reasoning_examples(test_jsonl_path)
    result = evaluate_reasoning(model, tokenizer, examples, device="cuda:0")
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import json
from dataclasses import dataclass, field

import sentencepiece as spm
import torch

from scripts.eval.eval_generation import GREEDY_TEMPERATURE
from scripts.model.transformer import MonolingualDecoderLM

DEFAULT_MAX_NEW_TOKENS = 8  # answers are always a single entity name or a fixed tie-word, never more than a few subwords
DEFAULT_N_QUALITATIVE = 20


def load_reasoning_examples(jsonl_path: Path) -> list[dict]:
    """
    Purpose: Read a reasoning dataset split (ReasoningExample JSON records)
        back into plain dicts for evaluation -- deliberately not the
        tokenized ReasoningDataset representation (scripts.train.finetune_dataset),
        since eval needs the raw prompt/answer text for generation-based scoring.
    Parameters:
        jsonl_path: Path to a {train,val,test}.jsonl written by generate.py.
    Return: List of record dicts (at least "prompt", "answer", "template_family" keys).
    """
    examples = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def normalize_answer(text: str) -> str:
    """
    Purpose: Light normalization before exact-match comparison -- strip
        surrounding whitespace and any trailing punctuation the model might
        generate. Answers are always entity names or a fixed tie-word (see
        generate_reasoning.py's schema note), never numbers, so no
        Devanagari-numeral handling is needed here.
    """
    return text.strip().rstrip("।.,!?॥ ").strip()


def generate_answer(model: MonolingualDecoderLM, tokenizer: spm.SentencePieceProcessor, prompt: str, device: str, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS) -> str:
    """
    Purpose: Greedily generate a short answer continuation for one prompt.
        MonolingualDecoderLM.generate() has no early-stopping-on-eos (always
        runs the full max_new_tokens) -- this function post-processes by
        slicing at the first eos_id in the newly generated span before decoding.
    Parameters:
        model: Loaded MonolingualDecoderLM (eval-mode toggling handled by predict_all/evaluate_reasoning).
        tokenizer: The language's SentencePieceProcessor.
        prompt: Prompt text (already ends in the language's ANSWER_PREFIX, per generate_reasoning.py).
        device: e.g. "cuda:0".
        max_new_tokens: Generation budget.
    Return: Decoded answer text (post-eos-truncation).
    """
    prompt_ids = tokenizer.encode(prompt, out_type=int)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = model.generate(idx, max_new_tokens=max_new_tokens, temperature=GREEDY_TEMPERATURE)
    new_ids = generated[0, len(prompt_ids) :].tolist()
    eos_id = tokenizer.eos_id()
    if eos_id in new_ids:
        new_ids = new_ids[: new_ids.index(eos_id)]
    return tokenizer.decode(new_ids)


def predict_all(model: MonolingualDecoderLM, tokenizer: spm.SentencePieceProcessor, examples: list[dict], device: str, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS) -> list[str]:
    """
    Purpose: Generate answers for every example, toggling the model to eval
        mode for the duration and restoring whatever mode it was in
        beforehand -- safe to call mid-training-loop (see scripts.train.finetune's
        periodic validation) without leaving dropout disabled for subsequent
        training steps.
    Parameters:
        model, tokenizer, device, max_new_tokens: See generate_answer.
        examples: List of dicts with a "prompt" key (see load_reasoning_examples).
    Return: List of decoded answer strings, same order as `examples`.
    """
    was_training = model.training
    model.eval()
    with torch.no_grad():
        predictions = [generate_answer(model, tokenizer, ex["prompt"], device, max_new_tokens) for ex in examples]
    if was_training:
        model.train()
    return predictions


@dataclass
class ReasoningEvalResult:
    """
    Purpose: Full output of scoring a set of predictions against their
        ground-truth examples -- overall exact-match, per-template-family
        breakdown (families differ meaningfully in difficulty, especially
        the chain_5hop structural holdout), and a stratified qualitative sample.
    """

    exact_match: float
    per_family: dict[str, float] = field(default_factory=dict)
    n_examples: int = 0
    qualitative: list[dict] = field(default_factory=list)


def score_predictions(examples: list[dict], predictions: list[str], n_qualitative: int = DEFAULT_N_QUALITATIVE) -> ReasoningEvalResult:
    """
    Purpose: Pure scoring logic, decoupled from generation so it's testable
        with canned predictions and no real model (see test_eval_reasoning.py).
    Parameters:
        examples: List of dicts with "prompt", "answer", "template_family" (see load_reasoning_examples).
        predictions: Decoded model answers, same order/length as `examples`.
        n_qualitative: How many (prompt, gold, predicted, correct) rows to keep for the report.
    Return: ReasoningEvalResult.
    """
    assert len(examples) == len(predictions), f"examples/predictions length mismatch: {len(examples)} vs {len(predictions)}"
    correct_by_family: dict[str, int] = {}
    total_by_family: dict[str, int] = {}
    qualitative = []
    n_correct = 0

    for ex, pred in zip(examples, predictions):
        family = ex["template_family"]
        is_correct = normalize_answer(pred) == normalize_answer(ex["answer"])
        total_by_family[family] = total_by_family.get(family, 0) + 1
        if is_correct:
            correct_by_family[family] = correct_by_family.get(family, 0) + 1
            n_correct += 1
        if len(qualitative) < n_qualitative:
            qualitative.append({"prompt": ex["prompt"], "gold": ex["answer"], "predicted": pred, "correct": is_correct, "template_family": family})

    per_family = {family: correct_by_family.get(family, 0) / total for family, total in total_by_family.items()}
    exact_match = n_correct / len(examples) if examples else 0.0
    return ReasoningEvalResult(exact_match=exact_match, per_family=per_family, n_examples=len(examples), qualitative=qualitative)


def evaluate_reasoning(
    model: MonolingualDecoderLM, tokenizer: spm.SentencePieceProcessor, examples: list[dict], device: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, n_qualitative: int = DEFAULT_N_QUALITATIVE,
) -> ReasoningEvalResult:
    """
    Purpose: Generate + score in one call -- the common case. See predict_all
        and score_predictions for the two halves this composes.
    """
    predictions = predict_all(model, tokenizer, examples, device, max_new_tokens)
    return score_predictions(examples, predictions, n_qualitative)


def build_paired_qualitative(examples: list[dict], pretrained_predictions: list[str], finetuned_predictions: list[str], n: int = DEFAULT_N_QUALITATIVE) -> list[dict]:
    """
    Purpose: Combine two independently generated prediction sets (pretrained
        vs finetuned, same examples/order) into paired rows -- lets the
        report show the same prompt answered by both models side by side,
        rather than two separately-run files that could drift on which
        examples got sampled. Used by <lang>/eval/run_reasoning_eval.py.
    Parameters:
        examples: List of dicts (see load_reasoning_examples).
        pretrained_predictions, finetuned_predictions: Same order/length as `examples`.
        n: How many paired rows to keep.
    Return: List of {"prompt", "gold", "template_family", "pretrained_pred",
        "finetuned_pred", "correct_pretrained", "correct_finetuned"} dicts.
    """
    rows = []
    for ex, pretrained_pred, finetuned_pred in zip(examples, pretrained_predictions, finetuned_predictions):
        if len(rows) >= n:
            break
        gold = normalize_answer(ex["answer"])
        rows.append({
            "prompt": ex["prompt"], "gold": ex["answer"], "template_family": ex["template_family"],
            "pretrained_pred": pretrained_pred, "finetuned_pred": finetuned_pred,
            "correct_pretrained": normalize_answer(pretrained_pred) == gold,
            "correct_finetuned": normalize_answer(finetuned_pred) == gold,
        })
    return rows
