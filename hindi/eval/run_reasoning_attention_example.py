"""
run_reasoning_attention_example.py (hindi.eval)

Purpose: CLI entry point -- renders a token-labeled attention figure for a
real comparative-reasoning prompt drawn from the generated synthetic
reasoning test set, rather than a separately hand-picked sentence (see
hindi/eval/run_example_attention.py) -- satisfies Phase 3's requirement to
comment on attention "especially on comparative-reasoning prompts" using
already-vetted, already-leakage-checked text instead of new hand-authored
Hindi. Sources the first `transitive_3`-family example in the test set
(multi-clause chained-comparison structure, good coverage for what an
attention head could plausibly pick up on). Thin wrapper around
scripts/eval/attention_metrics.py.

Usage:
    uv run hindi/eval/run_reasoning_attention_example.py --checkpoint hindi/train/checkpoints/latest.pt --tag pretrained
    uv run hindi/eval/run_reasoning_attention_example.py --checkpoint hindi/train/checkpoints_finetune/latest.pt --tag finetuned
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import argparse

import sentencepiece as spm

from hindi.configs.config import LANG, get_model_config, get_paths
from scripts.common.checkpoint import load_checkpoint
from scripts.common.paths import get_repo_root
from scripts.eval.attention_metrics import plot_token_attention
from scripts.eval.eval_reasoning import load_reasoning_examples
from scripts.model.transformer import MonolingualDecoderLM

REPRESENTATIVE_FAMILY = "transitive_3"


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a token-labeled attention figure for a real comparative-reasoning prompt (Hindi).")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Defaults to hindi/train/checkpoints/latest.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--report-dir", default="report/phase3/figures", help="Output figures directory, relative to repo root.")
    parser.add_argument("--tag", default="", help="Suffix (e.g. 'pretrained'/'finetuned') appended to the output filename so multiple runs don't collide.")
    args = parser.parse_args()

    paths = get_paths()
    checkpoint_path = args.checkpoint or (paths["checkpoint_dir"] / "latest.pt")
    suffix = f"_{args.tag}" if args.tag else ""

    model_config = get_model_config()
    model = MonolingualDecoderLM(model_config).to(args.device)
    load_checkpoint(checkpoint_path, model, map_location=args.device)
    model.eval()

    tokenizer = spm.SentencePieceProcessor(model_file=str(paths["tokenizer_model"]))

    test_examples = load_reasoning_examples(paths["reasoning_test_jsonl"])
    example = next(ex for ex in test_examples if ex["template_family"] == REPRESENTATIVE_FAMILY)

    out_path = get_repo_root() / args.report_dir / f"{LANG}_reasoning_attention{suffix}.png"
    plot_token_attention(model, tokenizer, example["prompt"], out_path, device=args.device)
    print(f"[{LANG.upper()}] reasoning-prompt attention figure ({REPRESENTATIVE_FAMILY}): {out_path}")
    print(f"[{LANG.upper()}] source prompt: {example['prompt']}")


if __name__ == "__main__":
    main()
