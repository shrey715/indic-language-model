"""
pretrain.py (nepali.train)

Purpose: CLI entry point -- pretrains Nepali's decoder-only Transformer LM
on its own binarized corpus, independent of Hindi's (own weights, own
optimizer state, own checkpoints, own GPU process(es)). Thin wrapper around
the shared training loop in scripts/train/pretrain.py.

max_steps defaults to a corpus-derived recommendation (see
scripts.train.pretrain.recommend_max_steps) read from
nepali/data/binarized/meta.json, written by nepali/train/binarize.py -- run
that first. --max-steps overrides it (used for the smoke test); --epochs
scales the recommendation to target more than one full pass over the corpus.

Multi-GPU: launch with `torchrun --standalone --nproc_per_node=N` to train
across N GPUs via DistributedDataParallel -- --device is ignored in that
case (each process's GPU is chosen from its LOCAL_RANK instead). A plain
`uv run` invocation (no torchrun) stays single-process/single-GPU, using
--device as before.

--ablation-no-pos-emb trains the bonus no-positional-embedding variant into
a separate checkpoint dir, reusing this same script and the same shared
training loop -- see scripts/model/transformer.py's ModelConfig.use_pos_emb.

Usage:
    uv run nepali/train/pretrain.py --device cuda:1
    uv run nepali/train/pretrain.py --device cuda:1 --max-steps 50   # smoke test
    uv run nepali/train/pretrain.py --device cuda:1 --resume-from nepali/train/checkpoints/latest.pt
    uv run nepali/train/pretrain.py --device cuda:1 --ablation-no-pos-emb
    torchrun --standalone --nproc_per_node=2 nepali/train/pretrain.py --epochs 4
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
import os

from nepali.configs.config import LANG, get_model_config, get_paths, get_train_config
from scripts.train.pretrain import recommend_max_steps, run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain Nepali's decoder-only Transformer LM.")
    parser.add_argument("--device", default="cuda:1", help="Ignored under torchrun -- device is chosen from LOCAL_RANK instead.")
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Override the corpus-derived step budget (e.g. for a smoke test). Takes precedence over --epochs.")
    parser.add_argument("--epochs", type=float, default=1.0, help="Target number of full passes over the training corpus (default 1.0).")
    parser.add_argument("--ablation-no-pos-emb", action="store_true", help="Bonus: train without learned positional embeddings, into a separate checkpoint dir.")
    parser.add_argument("--no-wandb", action="store_true", help="Skip wandb logging (local metrics.jsonl/run.log still written).")
    args = parser.parse_args()

    paths = get_paths()
    model_config = get_model_config()
    model_config.use_pos_emb = not args.ablation_no_pos_emb

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_main = int(os.environ.get("RANK", 0)) == 0

    max_steps = args.max_steps
    if max_steps is None:
        if paths["meta_json"].exists():
            meta = json.loads(paths["meta_json"].read_text(encoding="utf-8"))
            n_train_tokens = meta["splits"]["train"]["n_tokens"]
            train_config_for_budget = get_train_config()
            max_steps = recommend_max_steps(n_train_tokens, model_config, train_config_for_budget, world_size=world_size, target_epochs=args.epochs)
            if is_main:
                print(f"[{LANG.upper()}] corpus-derived max_steps={max_steps:,} for {args.epochs}x epochs, world_size={world_size} (from {paths['meta_json']})")
        elif is_main:
            print(f"[{LANG.upper()}] {paths['meta_json']} not found -- run nepali/train/binarize.py first. Using TrainConfig default max_steps.")

    train_config = get_train_config(max_steps=max_steps)

    checkpoint_dir = paths["checkpoint_dir"]
    log_dir = paths["log_dir"]
    if args.ablation_no_pos_emb:
        checkpoint_dir = checkpoint_dir.with_name(checkpoint_dir.name + "_no_pos_emb")
        log_dir = log_dir.with_name(log_dir.name + "_no_pos_emb")

    run_training(
        model_config, train_config,
        data_dir=paths["binarized_dir"], checkpoint_dir=checkpoint_dir, log_dir=log_dir,
        lang=LANG, device=args.device, resume_from=args.resume_from, use_wandb=not args.no_wandb,
        run_variant="no_pos_emb" if args.ablation_no_pos_emb else "main",
    )


if __name__ == "__main__":
    main()
