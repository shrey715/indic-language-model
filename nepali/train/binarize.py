"""
binarize.py (nepali.train)

Purpose: CLI entry point -- tokenizes Nepali's cleaned train/val/test JSONL
into flat uint16 memmap shards for pretraining, independent of Hindi's own
binarization (own tokenizer, own corpus, own output files). Thin wrapper
around the shared logic in scripts/train/dataset.py.

Usage:
    uv run nepali/train/binarize.py
    uv run nepali/train/binarize.py --splits val test   # skip the slow train split for a quick check
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import argparse

from nepali.configs.config import LANG, get_model_config, get_paths, get_train_config
from scripts.model.transformer import MonolingualDecoderLM
from scripts.train.dataset import binarize_split, write_meta
from scripts.train.pretrain import recommend_max_steps

SPLIT_JSONL_KEYS = {"train": "train_jsonl", "val": "val_jsonl", "test": "test_jsonl"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Binarize Nepali's cleaned corpus into uint16 memmap shards.")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    args = parser.parse_args()

    paths = get_paths()
    split_stats = {}
    for split in args.splits:
        jsonl_path = paths[SPLIT_JSONL_KEYS[split]]
        out_bin_path = paths["binarized_dir"] / f"{split}.bin"
        print(f"[{LANG.upper()}] Binarizing {split}: {jsonl_path} -> {out_bin_path}")
        stats = binarize_split(jsonl_path, paths["tokenizer_model"], out_bin_path)
        print(f"  docs={stats.n_docs:,} tokens={stats.n_tokens:,} bytes={stats.n_bytes:,}")
        split_stats[split] = stats

    write_meta(paths["meta_json"], LANG, paths["tokenizer_model"], split_stats)
    print(f"[{LANG.upper()}] meta written to {paths['meta_json']}")

    if "train" in split_stats:
        model_config = get_model_config()
        n_params = MonolingualDecoderLM(model_config).num_parameters()
        train_config = get_train_config()
        recommended = recommend_max_steps(split_stats["train"].n_tokens, model_config, train_config)
        print(f"[{LANG.upper()}] params={n_params:,} recommended max_steps={recommended:,} (full corpus, ~1 epoch -- not Chinchilla-capped)")


if __name__ == "__main__":
    main()
