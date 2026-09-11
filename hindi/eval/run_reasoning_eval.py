"""
run_reasoning_eval.py (hindi.eval)

Purpose: CLI entry point -- evaluates Hindi's PRETRAINED and FINETUNED
checkpoints against the identical held-out reasoning test set in one
invocation (same examples, same order), so the report can show
pretrained-vs-finetuned exact-match plus paired qualitative examples (same
prompt, both models' predictions side by side) rather than two
independently-run files that could drift on which examples got sampled.
Thin wrapper around scripts/eval/eval_reasoning.py.

Usage:
    uv run hindi/eval/run_reasoning_eval.py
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

import sentencepiece as spm

from hindi.configs.config import LANG, get_model_config, get_paths
import scripts.processing.synthetic.phrasebank_hindi as pb
from scripts.common.checkpoint import load_checkpoint, peek_checkpoint_config
from scripts.common.paths import get_repo_root
from scripts.eval.eval_reasoning import build_paired_qualitative, load_reasoning_examples, predict_all, predict_all_restricted, score_predictions
from scripts.model.transformer import MonolingualDecoderLM


def _load_model(checkpoint_path: Path, device: str) -> MonolingualDecoderLM:
    model_config = get_model_config()
    model_config.use_pos_emb = peek_checkpoint_config(checkpoint_path).get("use_pos_emb", True)
    model = MonolingualDecoderLM(model_config).to(device)
    load_checkpoint(checkpoint_path, model, map_location=device)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Hindi's pretrained vs finetuned checkpoints on the synthetic reasoning test set.")
    parser.add_argument("--pretrained-checkpoint", type=Path, default=None, help="Defaults to hindi/train/checkpoints/latest.pt")
    parser.add_argument("--finetuned-checkpoint", type=Path, default=None, help="Defaults to hindi/train/checkpoints_finetune/latest.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=None, help="Defaults to hindi/eval/reasoning_results.json")
    args = parser.parse_args()

    paths = get_paths()
    pretrained_checkpoint = args.pretrained_checkpoint or (paths["checkpoint_dir"] / "latest.pt")
    finetuned_checkpoint = args.finetuned_checkpoint or (paths["finetune_checkpoint_dir"] / "latest.pt")

    tokenizer = spm.SentencePieceProcessor(model_file=str(paths["tokenizer_model"]))
    examples = load_reasoning_examples(paths["reasoning_test_jsonl"])

    pretrained_model = _load_model(pretrained_checkpoint, args.device)
    pretrained_preds = predict_all(pretrained_model, tokenizer, examples, args.device)
    pretrained_result = score_predictions(examples, pretrained_preds)
    pretrained_preds_restricted = predict_all_restricted(pretrained_model, tokenizer, examples, args.device, pb.TIE_WORD)
    pretrained_result_restricted = score_predictions(examples, pretrained_preds_restricted)
    del pretrained_model
    print(f"[{LANG.upper()}] pretrained exact_match={pretrained_result.exact_match:.3f} restricted={pretrained_result_restricted.exact_match:.3f} per_family={pretrained_result.per_family}")

    finetuned_model = _load_model(finetuned_checkpoint, args.device)
    finetuned_preds = predict_all(finetuned_model, tokenizer, examples, args.device)
    finetuned_result = score_predictions(examples, finetuned_preds)
    finetuned_preds_restricted = predict_all_restricted(finetuned_model, tokenizer, examples, args.device, pb.TIE_WORD)
    finetuned_result_restricted = score_predictions(examples, finetuned_preds_restricted)
    print(f"[{LANG.upper()}] finetuned  exact_match={finetuned_result.exact_match:.3f} restricted={finetuned_result_restricted.exact_match:.3f} per_family={finetuned_result.per_family}")

    qualitative = build_paired_qualitative(examples, pretrained_preds, finetuned_preds)

    results = {
        "pretrained": {"exact_match": pretrained_result.exact_match, "per_family": pretrained_result.per_family, "n_examples": pretrained_result.n_examples},
        "finetuned": {"exact_match": finetuned_result.exact_match, "per_family": finetuned_result.per_family, "n_examples": finetuned_result.n_examples},
        "pretrained_restricted": {"exact_match": pretrained_result_restricted.exact_match, "per_family": pretrained_result_restricted.per_family, "n_examples": pretrained_result_restricted.n_examples},
        "finetuned_restricted": {"exact_match": finetuned_result_restricted.exact_match, "per_family": finetuned_result_restricted.per_family, "n_examples": finetuned_result_restricted.n_examples},
        "qualitative_examples": qualitative,
    }

    out_path = args.output or (get_repo_root() / LANG / "eval" / "reasoning_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{LANG.upper()}] reasoning eval results written to {out_path}")


if __name__ == "__main__":
    main()
