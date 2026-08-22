"""
run_example_attention.py (nepali.eval)

Purpose: CLI entry point -- renders a token-labeled attention figure for one
short, hand-picked Nepali sentence ("The king is sitting on his own
throne"), chosen for clear subject-verb agreement (राजा ... बसेका छन्) and a
possessive-noun binding (आफ्नो ... सिंहासनमा) that an attention head could
plausibly pick up on. Complements run_attention_analysis.py's
position-indexed, full-held-out-document heatmaps (what the entropy/distance
metrics in report.tex are computed from) with a legible, word-level
illustration. Thin wrapper around scripts/eval/attention_metrics.py.

Usage:
    uv run nepali/eval/run_example_attention.py --checkpoint nepali/train/checkpoints/latest.pt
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

from nepali.configs.config import LANG, get_model_config, get_paths
from scripts.common.checkpoint import load_checkpoint
from scripts.common.paths import get_repo_root
from scripts.eval.attention_metrics import plot_token_attention
from scripts.model.transformer import MonolingualDecoderLM

EXAMPLE_SENTENCE = "राजा आफ्नो सिंहासनमा बसेका छन्।"


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a token-labeled example-sentence attention figure for Nepali.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Defaults to nepali/train/checkpoints/latest.pt")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    paths = get_paths()
    checkpoint_path = args.checkpoint or (paths["checkpoint_dir"] / "latest.pt")

    model_config = get_model_config()
    model = MonolingualDecoderLM(model_config).to(args.device)
    load_checkpoint(checkpoint_path, model, map_location=args.device)
    model.eval()

    tokenizer = spm.SentencePieceProcessor(model_file=str(paths["tokenizer_model"]))

    out_path = get_repo_root() / "report" / "phase2" / "figures" / f"{LANG}_example_sentence_attention.png"
    plot_token_attention(model, tokenizer, EXAMPLE_SENTENCE, out_path, device=args.device)
    print(f"[{LANG.upper()}] example-sentence attention figure: {out_path}")


if __name__ == "__main__":
    main()
