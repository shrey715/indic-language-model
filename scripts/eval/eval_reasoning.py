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
DEFAULT_RESTRICTED_BATCH_SIZE = 256  # rows per forward/generate call, chunked to bound peak GPU memory -- see predict_all and _batch_length_normalized_logprobs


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


def generate_answer(model: MonolingualDecoderLM, tokenizer: spm.SentencePieceProcessor, prompt: str, device: str, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, temperature: float = GREEDY_TEMPERATURE) -> str:
    """
    Purpose: Generate a short answer continuation for one prompt (greedy by
        default). MonolingualDecoderLM.generate() has no early-stopping-on-eos
        (always runs the full max_new_tokens) -- this function post-processes
        by slicing at the first eos_id in the newly generated span before
        decoding, so a correct answer followed by eos isn't run into whatever
        the model free-continues with afterward (this matters even for a
        near-greedy temperature: the model's top-1 choice past its own eos is
        just ordinary next-token prediction, not "no more to say").
    Parameters:
        model: Loaded MonolingualDecoderLM (eval-mode toggling handled by predict_all/evaluate_reasoning).
        tokenizer: The language's SentencePieceProcessor.
        prompt: Prompt text (already ends in the language's ANSWER_PREFIX, per generate_reasoning.py).
        device: e.g. "cuda:0".
        max_new_tokens: Generation budget.
        temperature: Sampling temperature; defaults to GREEDY_TEMPERATURE
            (near-argmax, what evaluation uses) -- callers wanting exploratory
            sampling (e.g. webapp/app.py's temperature slider) pass their own.
    Return: Decoded answer text (post-eos-truncation).
    """
    prompt_ids = tokenizer.encode(prompt, out_type=int)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature)
    new_ids = generated[0, len(prompt_ids) :].tolist()
    eos_id = tokenizer.eos_id()
    if eos_id in new_ids:
        new_ids = new_ids[: new_ids.index(eos_id)]
    return tokenizer.decode(new_ids)


def predict_all(model: MonolingualDecoderLM, tokenizer: spm.SentencePieceProcessor, examples: list[dict], device: str, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, max_batch_size: int = DEFAULT_RESTRICTED_BATCH_SIZE) -> list[str]:
    """
    Purpose: Generate answers for every example, toggling the model to eval
        mode for the duration and restoring whatever mode it was in
        beforehand -- safe to call mid-training-loop (see scripts.train.finetune's
        periodic validation) without leaving dropout disabled for subsequent
        training steps. Examples are grouped by their exact tokenized prompt
        length and generated in batches per length group (chunked to
        max_batch_size) instead of one model.generate() call per example --
        the dominant cost at eval scale, since each individual call is
        itself max_new_tokens sequential forward passes. No padding is
        needed within a length group (every row has identical real length),
        so this needs no changes to the model's absolute-position-embedding
        / causal-mask-only attention, unlike batching across mixed lengths
        would (that needs left-padding plus a per-row position offset this
        architecture doesn't support -- see _batch_length_normalized_logprobs
        for why right-padding is fine for pure scoring but generation is
        different: a short row's *next real token* must land immediately
        after its own prompt, not after shared trailing padding).
    Parameters:
        model, tokenizer, device, max_new_tokens: See generate_answer.
        examples: List of dicts with a "prompt" key (see load_reasoning_examples).
        max_batch_size: Rows per generate() call, chunked to bound peak GPU memory.
    Return: List of decoded answer strings, same order as `examples`.
    """
    was_training = model.training
    model.eval()

    prompt_ids_list = [tokenizer.encode(ex["prompt"], out_type=int) for ex in examples]
    eos_id = tokenizer.eos_id()
    length_groups: dict[int, list[int]] = {}
    for i, ids in enumerate(prompt_ids_list):
        length_groups.setdefault(len(ids), []).append(i)

    predictions: list[str | None] = [None] * len(examples)
    with torch.no_grad():
        for indices in length_groups.values():
            for start in range(0, len(indices), max_batch_size):
                chunk = indices[start : start + max_batch_size]
                idx = torch.tensor([prompt_ids_list[i] for i in chunk], dtype=torch.long, device=device)
                generated = model.generate(idx, max_new_tokens=max_new_tokens, temperature=GREEDY_TEMPERATURE)
                prompt_len = idx.size(1)
                for row, i in enumerate(chunk):
                    new_ids = generated[row, prompt_len:].tolist()
                    if eos_id in new_ids:
                        new_ids = new_ids[: new_ids.index(eos_id)]
                    predictions[i] = tokenizer.decode(new_ids)

    if was_training:
        model.train()
    return predictions


def candidate_answers(example: dict, tie_word: str) -> list[str]:
    """
    Purpose: The legal answer space for one example -- its own named
        entities plus the language's fixed tie-word, deduplicated and
        order-preserving. Every example's answer is one of these (see
        generate_reasoning.py's schema note / test_answers_are_always_entity_names_or_tie_word),
        so this is exactly the candidate set predict_all_restricted scores
        over, rather than the model's full open vocabulary.
    Parameters:
        example: A dict with an "entities" key (see load_reasoning_examples).
        tie_word: The language's fixed "equal" answer word (e.g. pb.TIE_WORD).
    Return: Deduplicated list of candidate answer strings.
    """
    candidates = []
    for entity in example["entities"]:
        if entity not in candidates:
            candidates.append(entity)
    if tie_word not in candidates:
        candidates.append(tie_word)
    return candidates


def _batch_length_normalized_logprobs(model: MonolingualDecoderLM, rows: list[tuple[list[int], list[int]]], device: str, pad_id: int, max_batch_size: int = DEFAULT_RESTRICTED_BATCH_SIZE) -> list[float]:
    """
    Purpose: Mean per-token log-probability the model assigns to each row's
        candidate-answer tokens immediately following its prompt, via
        teacher forcing -- batched across many (prompt, candidate) rows in a
        handful of large forward calls instead of one call per row (the
        original implementation's bottleneck: scoring a 4,500-example test
        set with ~3 candidates each meant ~15,000 individual single-row GPU
        calls, dominated by Python/CUDA-dispatch overhead rather than actual
        compute for a 26M-parameter model). Rows are right-padded to each
        chunk's max length with `pad_id`; this is safe under pure causal
        masking -- padding only ever appears after a row's real content, so
        it can never affect an earlier real position's attention or logits,
        the same reasoning scripts/train/finetune_dataset.py already relies
        on for its own right-padded training batches.
    Parameters:
        model: Loaded MonolingualDecoderLM.
        rows: (prompt_ids, candidate_ids) pairs -- candidate_ids already
            includes its trailing eos (see predict_all_restricted).
        device: e.g. "cuda:0".
        pad_id: Filler id for right-padding (the tokenizer's eos_id, per
            finetune_dataset.py's established convention).
        max_batch_size: Rows per forward call, chunked to bound peak GPU memory.
    Return: Mean log-probability per row's candidate span, same order as `rows`.
    """
    scores = [0.0] * len(rows)
    for start in range(0, len(rows), max_batch_size):
        chunk = rows[start : start + max_batch_size]
        chunk_max_len = max(len(prompt_ids) + len(candidate_ids) for prompt_ids, candidate_ids in chunk)
        chunk_max_len = min(chunk_max_len, model.config.max_seq_len)

        batch_ids = []
        for prompt_ids, candidate_ids in chunk:
            full_ids = (prompt_ids + candidate_ids)[:chunk_max_len]
            batch_ids.append(full_ids + [pad_id] * (chunk_max_len - len(full_ids)))
        idx = torch.tensor(batch_ids, dtype=torch.long, device=device)
        logits, _ = model(idx)
        log_probs = torch.log_softmax(logits, dim=-1)

        for i, (prompt_ids, candidate_ids) in enumerate(chunk):
            total = 0.0
            for t, target_id in enumerate(candidate_ids):
                pos = len(prompt_ids) + t - 1  # logits at position `pos` predict the token at `pos + 1`
                if pos >= chunk_max_len - 1:
                    break  # candidate tail truncated away by the max_seq_len cap above (never happens in practice)
                total += log_probs[i, pos, target_id].item()
            scores[start + i] = total / len(candidate_ids)
    return scores


def predict_all_restricted(model: MonolingualDecoderLM, tokenizer: spm.SentencePieceProcessor, examples: list[dict], device: str, tie_word: str, max_batch_size: int = DEFAULT_RESTRICTED_BATCH_SIZE) -> list[str]:
    """
    Purpose: Answer-constrained alternative to predict_all -- instead of
        scoring whatever text free greedy generation happens to produce,
        teacher-forces every legal candidate answer (candidate_answers) and
        returns the one with the highest length-normalized log-probability.
        This isolates whether the model ranks the correct entity highest
        from whether unconstrained decoding happens to surface it -- see
        report/phase3/report.tex's discussion of the entity-hallucination
        failure mode this is meant to separate out. Every example's
        (prompt, candidate) rows across the whole call are flattened and
        scored together via _batch_length_normalized_logprobs, so this is a
        handful of large forward passes total, not one per candidate.
    Parameters:
        model, tokenizer, device: See predict_all.
        examples: List of dicts with "prompt" and "entities" keys.
        tie_word: The language's fixed "equal" answer word (see candidate_answers).
        max_batch_size: See _batch_length_normalized_logprobs.
    Return: List of predicted answer strings, same order as `examples`.
    """
    was_training = model.training
    model.eval()

    example_candidates = [candidate_answers(ex, tie_word) for ex in examples]
    prompt_ids_by_example = [tokenizer.encode(ex["prompt"], out_type=int) for ex in examples]
    rows: list[tuple[list[int], list[int]]] = []
    for prompt_ids, candidates in zip(prompt_ids_by_example, example_candidates):
        for candidate in candidates:
            candidate_ids = tokenizer.encode(candidate, out_type=int) + [tokenizer.eos_id()]
            rows.append((prompt_ids, candidate_ids))

    with torch.no_grad():
        scores = _batch_length_normalized_logprobs(model, rows, device, pad_id=tokenizer.eos_id(), max_batch_size=max_batch_size)

    predictions = []
    cursor = 0
    for candidates in example_candidates:
        n = len(candidates)
        example_scores = scores[cursor : cursor + n]
        cursor += n
        predictions.append(candidates[example_scores.index(max(example_scores))])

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
