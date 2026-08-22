"""
run_eval.py (nepali.eval)

Purpose: CLI entry point -- runs PPL/BPB and generation-quality evaluation
for Nepali's trained checkpoint against Nepali's own val/test data,
independent of Hindi's evaluation. Thin wrapper around
scripts/eval/eval_lm.py and scripts/eval/eval_generation.py.

Usage:
    uv run nepali/eval/run_eval.py --checkpoint nepali/train/checkpoints/latest.pt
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

from nepali.configs.config import LANG, get_model_config, get_paths
from scripts.common.checkpoint import load_checkpoint, peek_checkpoint_config
from scripts.common.paths import get_repo_root
from scripts.eval.eval_generation import run_generation_eval
from scripts.eval.eval_lm import evaluate_split
from scripts.model.transformer import MonolingualDecoderLM


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Nepali's trained checkpoint: PPL/BPB + generation quality.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Defaults to nepali/train/checkpoints/latest.pt")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    parser.add_argument("--skip-generation", action="store_true", help="Skip the (slower) generation-quality eval, PPL/BPB only.")
    parser.add_argument("--output", type=Path, default=None, help="Defaults to nepali/eval/results.json -- override to compare multiple checkpoints (e.g. the NoPE ablation) without overwriting each other.")
    args = parser.parse_args()

    paths = get_paths()
    checkpoint_path = args.checkpoint or (paths["checkpoint_dir"] / "latest.pt")
    meta = json.loads(paths["meta_json"].read_text(encoding="utf-8"))

    model_config = get_model_config()
    model_config.use_pos_emb = peek_checkpoint_config(checkpoint_path).get("use_pos_emb", True)
    model = MonolingualDecoderLM(model_config).to(args.device)
    load_checkpoint(checkpoint_path, model, map_location=args.device)
    model.eval()

    results = {}
    for split in args.splits:
        bin_path = paths["binarized_dir"] / f"{split}.bin"
        n_bytes = meta["splits"][split]["n_bytes"]
        result = evaluate_split(model, bin_path, n_bytes=n_bytes, seq_len=model_config.max_seq_len, device=args.device)
        print(f"[{LANG.upper()}] {split}: ppl={result.ppl:.3f} bpb={result.bpb:.4f} (tokens={result.n_tokens_scored:,})")
        results[split] = {"ppl": result.ppl, "bpb": result.bpb, "n_tokens_scored": result.n_tokens_scored}

    if not args.skip_generation:
        tokenizer = spm.SentencePieceProcessor(model_file=str(paths["tokenizer_model"]))
        gen_result = run_generation_eval(model, tokenizer, paths["test_jsonl"], device=args.device)
        for label, metrics in gen_result.metrics_by_temperature.items():
            print(f"[{LANG.upper()}] generation @ {label}: " + " ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
        results["generation"] = gen_result.metrics_by_temperature

    out_path = args.output or (get_repo_root() / LANG / "eval" / "results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{LANG.upper()}] results written to {out_path}")


if __name__ == "__main__":
    main()
