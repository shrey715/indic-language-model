"""
eval_generation.py (scripts.eval)

Purpose: Generation-quality evaluation -- decode continuations from
held-out prefixes at several sampling temperatures (plus greedy), score
them against the real continuation with BLEU-4/chrF++/ROUGE-L, and report
diversity/fluency diagnostics (repetition-4, distinct-1/2).

Usage:
    from scripts.eval.eval_generation import run_generation_eval
    result = run_generation_eval(model, tokenizer, test_jsonl_path, device="cuda:0")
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

import sacrebleu
import sentencepiece as spm
import torch
from rouge_score import rouge_scorer

from scripts.model.transformer import MonolingualDecoderLM

TEMPERATURES = [0.5, 1.0, 1.5]
GREEDY_TEMPERATURE = 1e-4  # generate()'s temperature floor -- effectively argmax sampling
PROMPT_TOKENS = 32
CONTINUATION_TOKENS = 64


def _ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def repetition_n(tokens: list[str], n: int = 4) -> float:
    """
    Purpose: Fraction of generated n-grams that are duplicates of another
        n-gram in the same text -- higher means more repetitive generation.
    """
    grams = _ngrams(tokens, n)
    if not grams:
        return 0.0
    return 1.0 - (len(set(grams)) / len(grams))


def distinct_n(tokens: list[str], n: int) -> float:
    """
    Purpose: Ratio of unique n-grams to total generated tokens (Li et al.
        2016 definition) -- higher means more lexically diverse generation.
    """
    if not tokens:
        return 0.0
    return len(set(_ngrams(tokens, n))) / len(tokens)


@dataclass
class GenerationSample:
    prompt_text: str
    reference_text: str
    generated_text: str
    temperature: float


@dataclass
class GenerationEvalResult:
    samples: list[GenerationSample]
    metrics_by_temperature: dict[str, dict[str, float]] = field(default_factory=dict)


def _load_held_out_docs(jsonl_path: Path, tokenizer: spm.SentencePieceProcessor, n_docs: int, min_tokens: int) -> list[list[int]]:
    """
    Purpose: Load n_docs documents from a held-out split with at least
        min_tokens tokens each (enough for a prompt + reference continuation).
    """
    docs = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if len(docs) >= n_docs:
                break
            line = line.strip()
            if not line:
                continue
            text = json.loads(line).get("text", "")
            if not text:
                continue
            ids = tokenizer.encode(text, out_type=int)
            if len(ids) >= min_tokens:
                docs.append(ids)
    return docs


def run_generation_eval(
    model: MonolingualDecoderLM,
    tokenizer: spm.SentencePieceProcessor,
    test_jsonl_path: Path,
    device: str,
    n_docs: int = 50,
    prompt_tokens: int = PROMPT_TOKENS,
    continuation_tokens: int = CONTINUATION_TOKENS,
) -> GenerationEvalResult:
    """
    Purpose: Generate continuations for n_docs held-out prefixes at each
        temperature in TEMPERATURES plus greedy, then score against the
        real continuation.
    Parameters:
        model: Loaded MonolingualDecoderLM, on device, in eval mode.
        tokenizer: The language's SentencePieceProcessor.
        test_jsonl_path: Path to the held-out test.jsonl.
        device: e.g. "cuda:0".
        n_docs: Number of held-out documents to sample prompts from.
        prompt_tokens: Prefix length used as the generation prompt.
        continuation_tokens: Number of new tokens to generate/reference.
    Return: GenerationEvalResult with per-sample text and aggregated
        BLEU-4/chrF++/ROUGE-L/repetition-4/distinct-1/distinct-2 per
        temperature.
    """
    docs = _load_held_out_docs(test_jsonl_path, tokenizer, n_docs, min_tokens=prompt_tokens + continuation_tokens)
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)

    all_samples: list[GenerationSample] = []
    metrics_by_temperature: dict[str, dict[str, float]] = {}

    temperature_settings = [(f"T={t}", t) for t in TEMPERATURES] + [("greedy", GREEDY_TEMPERATURE)]
    for label, temperature in temperature_settings:
        hyps, refs = [], []
        all_gen_word_tokens: list[str] = []

        for ids in docs:
            prompt_ids = ids[:prompt_tokens]
            reference_ids = ids[prompt_tokens : prompt_tokens + continuation_tokens]
            prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            generated_ids = model.generate(prompt_tensor, max_new_tokens=continuation_tokens, temperature=temperature)
            generated_continuation_ids = generated_ids[0, prompt_tokens:].tolist()

            prompt_text = tokenizer.decode(prompt_ids)
            reference_text = tokenizer.decode(reference_ids)
            generated_text = tokenizer.decode(generated_continuation_ids)

            all_samples.append(GenerationSample(prompt_text, reference_text, generated_text, temperature))
            hyps.append(generated_text)
            refs.append(reference_text)
            all_gen_word_tokens.extend(generated_text.split())

        bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize="none")
        chrf = sacrebleu.corpus_chrf(hyps, [refs])
        rouge_l_scores = [rouge.score(ref, hyp)["rougeL"].fmeasure for ref, hyp in zip(refs, hyps)]
        mean_rouge_l = sum(rouge_l_scores) / len(rouge_l_scores) if rouge_l_scores else 0.0

        metrics_by_temperature[label] = {
            "bleu4": bleu.score,
            "chrf++": chrf.score,
            "rouge_l": mean_rouge_l,
            "repetition_4": repetition_n(all_gen_word_tokens, 4),
            "distinct_1": distinct_n(all_gen_word_tokens, 1),
            "distinct_2": distinct_n(all_gen_word_tokens, 2),
        }

    return GenerationEvalResult(samples=all_samples, metrics_by_temperature=metrics_by_temperature)
