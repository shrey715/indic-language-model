"""
finetune.py (nepali.train)

Purpose: CLI entry point -- reasoning-finetunes Nepali's pretrained
decoder-only Transformer LM on Nepali's own synthetic reasoning dataset,
independent of Hindi's own finetuning. Thin wrapper around the shared loop
in scripts/train/finetune.py -- see hindi/train/finetune.py's docstring for
the full rationale (identical design, independent artifacts).

Usage:
    uv run nepali/train/finetune.py --device cuda:0
    uv run nepali/train/finetune.py --device cuda:0 --epochs 1 --no-wandb   # smoke test
    uv run nepali/train/finetune.py --device cuda:0 --resume-from nepali/train/checkpoints_finetune/latest.pt
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import argparse

from nepali.configs.config import LANG, get_finetune_config, get_model_config, get_paths
from scripts.common.checkpoint import peek_checkpoint_config
from scripts.train.finetune import run_finetuning


def main() -> None:
    parser = argparse.ArgumentParser(description="Reasoning-finetune Nepali's pretrained decoder-only Transformer LM.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pretrained-checkpoint", type=Path, default=None, help="Defaults to nepali/train/checkpoints/latest.pt")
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
