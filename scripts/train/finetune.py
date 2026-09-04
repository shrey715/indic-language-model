"""
finetune.py (scripts.train)

Purpose: Shared masked-cross-entropy reasoning-finetuning loop for
MonolingualDecoderLM, used by both languages' thin wrapper entry points
(<lang>/train/finetune.py) -- mirrors scripts/train/pretrain.py's
shared-loop/thin-wrapper split and reuses its LR-schedule/checkpoint/
logging machinery directly (imported, not reimplemented) so the two loops
can't drift apart on those shared concerns. Genuinely new code only where
the job genuinely differs from pretraining: epoch-based iteration over a
small finite (prompt, answer) example set (scripts.train.finetune_dataset)
instead of an infinite random-crop token stream, and a loss masked to the
answer span instead of every token.

Two distinct start paths (never confused with each other):
  - Fresh finetuning run (resume_from=None): load ONLY the pretrained
    model's weights (load_checkpoint with optimizer/scheduler/scaler
    omitted -- see scripts/common/checkpoint.py), then build a FRESH
    optimizer/scheduler -- the assignment's required "start from pretrained
    checkpoint, fresh optimizer" protocol.
  - Resumed finetuning run (resume_from set, e.g. after an interrupted
    session): full-state load (model + optimizer + scheduler + scaler +
    step/epoch), exactly like scripts.train.pretrain's resume path --
    reuses that same load_checkpoint call shape unchanged.

Logging/checkpointing conventions (metrics.jsonl, run.log, wandb) match
pretrain.py's exactly, written into a separate checkpoints_finetune/
logs_finetune directory pair per language (see <lang>/configs/config.py) so
this never touches the pretrained run's own checkpoints/logs.

Usage:
    from scripts.train.finetune import FinetuneConfig, run_finetuning
    run_finetuning(model_config, finetune_config, pretrained_checkpoint=...,
                    train_jsonl=..., val_jsonl=..., tokenizer_model=...,
                    checkpoint_dir=..., log_dir=..., lang="hindi", device="cuda:0")
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass

import sentencepiece as spm
import torch
import torch.nn.functional as F

from scripts.common.checkpoint import load_checkpoint, save_checkpoint
from scripts.eval.eval_reasoning import evaluate_reasoning, load_reasoning_examples
from scripts.model.transformer import ModelConfig, MonolingualDecoderLM
from scripts.train.finetune_dataset import ReasoningDataset, iter_batches
from scripts.train.pretrain import _lr_lambda_factory, _load_wandb_api_key_from_env_local

WANDB_PROJECT = "indic-language-models"
WANDB_GROUP = "phase3-finetune"
VAL_EVAL_SUBSAMPLE = 300  # periodic in-loop val exact-match uses a subsample for speed -- the authoritative full-test-set number comes from run_reasoning_eval.py


@dataclass
class FinetuneConfig:
    """
    Purpose: Reasoning-finetuning hyperparameters. lr is a standard SFT
        scale-down from pretraining's peak lr (~1/7.5x) to avoid
        catastrophic forgetting of pretrained language modeling ability;
        the rest are small-dataset-appropriate defaults for a ~25M param
        model finetuned on a few thousand short synthetic examples.
    """

    lr: float = 8e-5
    min_lr: float = 8e-6
    warmup_steps: int = 100
    epochs: int = 5
    batch_size: int = 32
    max_len: int = 64
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    log_every: int = 20
    eval_every_epoch: int = 1
    checkpoint_every_epoch: int = 1
    seed: int = 1337


def masked_cross_entropy(logits: torch.Tensor, y: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    """
    Purpose: Cross-entropy averaged only over positions where loss_mask==1
        (the answer span + trailing eos) -- prompt and padding positions
        contribute zero gradient. Implemented from raw F.cross_entropy plus
        a mask multiply, no library-provided masked-loss helper.
    Parameters:
        logits: (B, T, vocab_size).
        y: (B, T) target ids.
        loss_mask: (B, T) float32, 1.0 for answer-span positions, 0.0 elsewhere.
    Return: Scalar masked mean loss.
    """
    per_token = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="none").view(y.shape)
    return (per_token * loss_mask).sum() / loss_mask.sum().clamp(min=1.0)


def _estimate_val_loss(model: torch.nn.Module, val_dataset: ReasoningDataset, batch_size: int, device: str) -> float:
    """
    Purpose: Masked mean loss over the full val set (small enough for a
        full pass every time, unlike pretraining's random-subsample
        val-loss estimate).
    """
    model.eval()
    total_loss, total_mask = 0.0, 0.0
    with torch.no_grad():
        for x, y, loss_mask in iter_batches(val_dataset, batch_size, random.Random(0), device):
            logits, _ = model(x)
            per_token = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="none").view(y.shape)
            total_loss += (per_token * loss_mask).sum().item()
            total_mask += loss_mask.sum().item()
    model.train()
    return total_loss / max(total_mask, 1.0)


def run_finetuning(
    model_config: ModelConfig,
    finetune_config: FinetuneConfig,
    pretrained_checkpoint: Path,
    train_jsonl: Path,
    val_jsonl: Path,
    tokenizer_model: Path,
    checkpoint_dir: Path,
    log_dir: Path,
    lang: str,
    device: str,
    resume_from: Path | None = None,
    use_wandb: bool = True,
) -> None:
    """
    Purpose: Run (or resume) reasoning finetuning for one language's model.
        Single-process, single-GPU -- no DDP, unlike pretraining -- since
        the finetuning corpus is small enough that this is not compute-
        bound across multiple GPUs (see the Phase 3 plan's wall-clock estimate).
    Parameters:
        model_config: Architecture hyperparameters -- must match the
            pretrained checkpoint's architecture (use_pos_emb in particular;
            callers should set this from peek_checkpoint_config(pretrained_checkpoint)).
        finetune_config: Finetuning-loop hyperparameters (FinetuneConfig).
        pretrained_checkpoint: Path to the language's pretrained latest.pt --
            only used on a fresh (non-resumed) start, weights only.
        train_jsonl, val_jsonl: Paths to the reasoning dataset's train/val splits.
        tokenizer_model: Path to the language's (unchanged, frozen) SentencePiece .model file.
        checkpoint_dir: Directory to write step_NNNNNN.pt + latest.pt into
            (separate from the pretrained run's checkpoint_dir -- see <lang>/configs/config.py).
        log_dir: Directory to write metrics.jsonl + run.log into (likewise separate).
        lang: "hindi" or "nepali" -- labeling only, no path logic.
        device: e.g. "cuda:0".
        resume_from: If set, resume full state (model+optimizer+scheduler+
            scaler+step/epoch) from this *finetuning* checkpoint (not the
            original pretrained one) -- see module docstring's two start paths.
        use_wandb: Set False for smoke tests that shouldn't create a wandb run.
    Return: None.
    """
    random.seed(finetune_config.seed)
    torch.manual_seed(finetune_config.seed)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_model))
    train_dataset = ReasoningDataset(train_jsonl, tokenizer, finetune_config.max_len)
    val_dataset = ReasoningDataset(val_jsonl, tokenizer, finetune_config.max_len)
    val_examples_raw = load_reasoning_examples(val_jsonl)

    steps_per_epoch = math.ceil(len(train_dataset) / finetune_config.batch_size)
    total_steps = steps_per_epoch * finetune_config.epochs

    model = MonolingualDecoderLM(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=finetune_config.lr, betas=finetune_config.betas, weight_decay=finetune_config.weight_decay, fused=device.startswith("cuda")
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _lr_lambda_factory(finetune_config.warmup_steps, total_steps, finetune_config.min_lr / finetune_config.lr)
    )
    scaler = torch.amp.GradScaler(device="cuda" if device.startswith("cuda") else "cpu", enabled=device.startswith("cuda"))

    start_epoch = 0
    global_step = 0
    wandb_run_id = None
    resume_message = None

    if resume_from is not None and resume_from.exists():
        meta = load_checkpoint(resume_from, model, optimizer, scheduler, scaler, map_location=device)
        start_epoch = meta.epoch
        global_step = meta.step
        wandb_run_id = meta.wandb_run_id
        resume_message = f"[{lang.upper()}:finetune] resumed from {resume_from} at epoch={start_epoch} step={global_step}"
        print(resume_message)
    else:
        load_checkpoint(pretrained_checkpoint, model, map_location=device)  # weights only -- fresh optimizer/scheduler above
        print(f"[{lang.upper()}:finetune] loaded pretrained weights from {pretrained_checkpoint}, fresh optimizer/scheduler")

    wandb_run = None
    if use_wandb:
        import wandb

        if "WANDB_API_KEY" not in os.environ:
            _load_wandb_api_key_from_env_local(_repo_root)
        wandb_run = wandb.init(
            project=WANDB_PROJECT, group=WANDB_GROUP, name=f"{lang}-finetune", tags=[lang, "finetune"],
            id=wandb_run_id, resume="allow" if wandb_run_id else None,
            config={**asdict(model_config), **asdict(finetune_config), "lang": lang, "device": device},
        )
        wandb_run_id = wandb_run.id

    metrics_path = log_dir / "metrics.jsonl"
    run_log_path = log_dir / "run.log"
    run_log = open(run_log_path, "a", encoding="utf-8")
    if resume_message is not None:
        run_log.write(resume_message + "\n")
    run_log.write(f"=== [{lang}:finetune] run start at epoch={start_epoch}, device={device}, train_examples={len(train_dataset)}, epochs={finetune_config.epochs} ===\n")
    run_log.flush()

    start_time = time.time()
    val_loss = None  # populated once the first eval runs; carries forward for checkpoint metadata on non-eval epochs
    model.train()
    for epoch in range(start_epoch, finetune_config.epochs):
        epoch_rng = random.Random(finetune_config.seed + epoch)
        for x, y, loss_mask in iter_batches(train_dataset, finetune_config.batch_size, epoch_rng, device):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.float16, enabled=device.startswith("cuda")):
                logits, _ = model(x)
                loss = masked_cross_entropy(logits, y, loss_mask)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), finetune_config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            if global_step % finetune_config.log_every == 0:
                elapsed = time.time() - start_time
                record = {"epoch": epoch, "step": global_step, "train_loss": loss.item(), "lr": scheduler.get_last_lr()[0], "grad_norm": float(grad_norm), "wall_clock_s": elapsed}
                with open(metrics_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
                line = f"[{lang.upper()}:finetune] epoch={epoch} step={global_step} loss={loss.item():.4f} lr={record['lr']:.2e}"
                print(line)
                run_log.write(line + "\n")
                run_log.flush()
                if wandb_run is not None:
                    wandb_run.log(record, step=global_step)

            global_step += 1

        if epoch % finetune_config.eval_every_epoch == 0 or epoch == finetune_config.epochs - 1:
            val_loss = _estimate_val_loss(model, val_dataset, finetune_config.batch_size, device)
            subsample = val_examples_raw if len(val_examples_raw) <= VAL_EVAL_SUBSAMPLE else random.Random(epoch).sample(val_examples_raw, VAL_EVAL_SUBSAMPLE)
            eval_result = evaluate_reasoning(model, tokenizer, subsample, device)
            record = {"epoch": epoch, "step": global_step, "val_loss": val_loss, "val_exact_match": eval_result.exact_match}
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            line = f"[{lang.upper()}:finetune] epoch={epoch} val_loss={val_loss:.4f} val_exact_match={eval_result.exact_match:.3f} (n={len(subsample)})"
            print(line)
            run_log.write(line + "\n")
            run_log.flush()
            if wandb_run is not None:
                wandb_run.log(record, step=global_step)

        if epoch % finetune_config.checkpoint_every_epoch == 0 or epoch == finetune_config.epochs - 1:
            ckpt_path = checkpoint_dir / f"epoch_{epoch:03d}.pt"
            save_checkpoint(
                ckpt_path, model, optimizer, scheduler, scaler,
                step=global_step, epoch=epoch + 1,
                config={**asdict(model_config), **asdict(finetune_config), "lang": lang, "pretrained_checkpoint": str(pretrained_checkpoint)},
                val_loss=val_loss, wandb_run_id=wandb_run_id,
            )
            shutil.copyfile(ckpt_path, checkpoint_dir / "latest.pt")
            print(f"[{lang.upper()}:finetune] checkpoint saved: {ckpt_path}")

    run_log.write(f"=== [{lang}:finetune] run complete at epoch={finetune_config.epochs} ===\n")
    run_log.close()
    if wandb_run is not None:
        wandb_run.finish()
