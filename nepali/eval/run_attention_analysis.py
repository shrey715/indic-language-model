"""
run_attention_analysis.py (nepali.eval)

Purpose: CLI entry point -- extracts attention weights from a Nepali
checkpoint at early/middle/late layers for one held-out example sequence,
computes per-head entropy/distance, and renders heatmap figures. Thin
wrapper around scripts/eval/attention_metrics.py.

--report-dir/--tag let this run against multiple checkpoints (Phase 2's
main pretrained model, and Phase 3's pretrained-vs-finetuned comparison)
without one run's output overwriting another's -- default values reproduce
Phase 2's original (untagged, report/phase2/figures/) behavior unchanged.

Usage:
    uv run nepali/eval/run_attention_analysis.py --checkpoint nepali/train/checkpoints/latest.pt
    uv run nepali/eval/run_attention_analysis.py --checkpoint nepali/train/checkpoints/latest.pt --report-dir report/phase3/figures --tag pretrained
    uv run nepali/eval/run_attention_analysis.py --checkpoint nepali/train/checkpoints_finetune/latest.pt --report-dir report/phase3/figures --tag finetuned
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
import torch

from nepali.configs.config import LANG, get_model_config, get_paths
from scripts.common.checkpoint import load_checkpoint
from scripts.common.paths import get_repo_root
from scripts.eval.attention_metrics import extract_and_plot
from scripts.model.transformer import MonolingualDecoderLM


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract attention entropy/distance + heatmaps for Nepali.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Defaults to nepali/train/checkpoints/latest.pt")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--report-dir", default="report/phase2/figures", help="Output figures directory, relative to repo root.")
    parser.add_argument("--tag", default="", help="Suffix (e.g. 'pretrained'/'finetuned') appended to output filenames so multiple runs don't collide.")
    args = parser.parse_args()

    paths = get_paths()
    checkpoint_path = args.checkpoint or (paths["checkpoint_dir"] / "latest.pt")
    suffix = f"_{args.tag}" if args.tag else ""

    model_config = get_model_config()
    model = MonolingualDecoderLM(model_config).to(args.device)
    load_checkpoint(checkpoint_path, model, map_location=args.device)
    model.eval()

    tokenizer = spm.SentencePieceProcessor(model_file=str(paths["tokenizer_model"]))
    with open(paths["test_jsonl"], "r", encoding="utf-8") as f:
        example_text = json.loads(f.readline())["text"]
    ids = tokenizer.encode(example_text, out_type=int)[: model_config.max_seq_len]
    idx = torch.tensor([ids], dtype=torch.long, device=args.device)

    out_path = get_repo_root() / args.report_dir / f"{LANG}_attention_heatmaps{suffix}.png"
    results = extract_and_plot(model, idx, out_path)

    summary = {}
    for layer, (entropy, distance) in results.items():
        summary[f"layer_{layer}"] = {"entropy_per_head": entropy.tolist(), "distance_per_head": distance.tolist()}
        print(f"[{LANG.upper()}] layer {layer}: entropy={entropy.tolist()} distance={distance.tolist()}")

    summary_path = get_repo_root() / LANG / "eval" / f"attention_summary{suffix}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{LANG.upper()}] heatmaps: {out_path}, summary: {summary_path}")


if __name__ == "__main__":
    main()
