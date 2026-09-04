"""
finetune.py (hindi.train)

Purpose: CLI entry point -- reasoning-finetunes Hindi's pretrained
decoder-only Transformer LM on Hindi's own synthetic reasoning dataset,
independent of Nepali's own finetuning (own weights, own optimizer state,
own checkpoints). Thin wrapper around the shared loop in
scripts/train/finetune.py.

Reads Hindi's tokenizer's use_pos_emb setting from the pretrained
checkpoint itself (peek_checkpoint_config) rather than assuming the main
variant, so this also works unchanged against the bonus NoPE-ablation
checkpoint if ever pointed at one.

Usage:
    uv run hindi/train/finetune.py --device cuda:0
    uv run hindi/train/finetune.py --device cuda:0 --epochs 1 --no-wandb   # smoke test
    uv run hindi/train/finetune.py --device cuda:0 --resume-from hindi/train/checkpoints_finetune/latest.pt
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import argparse

from hindi.configs.config import LANG, get_finetune_config, get_model_config, get_paths
from scripts.common.checkpoint import peek_checkpoint_config
from scripts.train.finetune import run_finetuning


def main() -> None:
    parser = argparse.ArgumentParser(description="Reasoning-finetune Hindi's pretrained decoder-only Transformer LM.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pretrained-checkpoint", type=Path, default=None, help="Defaults to hindi/train/checkpoints/latest.pt")
    parser.add_argument("--resume-from", type=Path, default=None, help="Resume an interrupted *finetuning* run (not the pretrained checkpoint).")
    parser.add_argument("--epochs", type=int, default=None, help="Override config.yaml's finetune.epochs (e.g. for a smoke test).")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    paths = get_paths()
    pretrained_checkpoint = args.pretrained_checkpoint or (paths["checkpoint_dir"] / "latest.pt")

    model_config = get_model_config()
    model_config.use_pos_emb = peek_checkpoint_config(pretrained_checkpoint).get("use_pos_emb", True)

    finetune_config = get_finetune_config()
    if args.epochs is not None:
        finetune_config.epochs = args.epochs

    run_finetuning(
        model_config, finetune_config, pretrained_checkpoint=pretrained_checkpoint,
        train_jsonl=paths["reasoning_train_jsonl"], val_jsonl=paths["reasoning_val_jsonl"],
        tokenizer_model=paths["tokenizer_model"], checkpoint_dir=paths["finetune_checkpoint_dir"],
        log_dir=paths["finetune_log_dir"], lang=LANG, device=args.device,
        resume_from=args.resume_from, use_wandb=not args.no_wandb,
    )


if __name__ == "__main__":
    main()
