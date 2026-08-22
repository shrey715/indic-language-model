"""
checkpoint.py (scripts.common)

Purpose: Shared save/load for full-state training checkpoints (model,
optimizer, scheduler, AMP scaler, step, epoch, config) -- generic enough
(not architecture- or language-specific) to live alongside paths.py rather
than embedded in scripts/train/pretrain.py, so scripts/eval/*.py can load a
checkpoint's model weights without importing the training loop.

Usage:
    from scripts.common.checkpoint import save_checkpoint, load_checkpoint
    save_checkpoint(path, model, optimizer, scheduler, scaler, step, epoch, config)
    meta = load_checkpoint(path, model, optimizer, scheduler, scaler)
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class CheckpointMeta:
    """
    Purpose: Non-model-state fields returned by load_checkpoint, for the
        caller to resume training loop bookkeeping (step counters, wandb
        run id) without reaching into a raw dict.
    """

    step: int
    epoch: int
    config: dict[str, Any]
    val_loss: float | None
    wandb_run_id: str | None


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    step: int,
    epoch: int,
    config: dict[str, Any],
    val_loss: float | None = None,
    wandb_run_id: str | None = None,
) -> None:
    """
    Purpose: Write a full-state checkpoint (model/optimizer/scheduler/scaler
        + bookkeeping) so training can resume bit-identically after an
        interruption.
    Parameters:
        path: Destination .pt path; parent dirs are created.
        model, optimizer, scheduler, scaler: Live training objects.
        step, epoch: Current training-loop counters.
        config: The run's resolved ModelConfig/TrainConfig as plain dicts,
            for reproducibility.
        val_loss: Most recent validation loss, if computed at this step.
        wandb_run_id: The active wandb run id, so --resume-from continues
            the same run instead of starting a new one.
    Return: None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "step": step,
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "config": config,
        "val_loss": val_loss,
        "wandb_run_id": wandb_run_id,
    }
    torch.save(state, path)


def peek_checkpoint_config(path: Path) -> dict[str, Any]:
    """
    Purpose: Read just a checkpoint's stored config dict, without needing a
        pre-built model to load weights into -- lets a caller pick the right
        ModelConfig (e.g. use_pos_emb) *before* constructing the model, so it
        doesn't have to already know which architecture variant produced a
        given checkpoint (e.g. the bonus no-positional-embedding ablation).
    Parameters:
        path: Checkpoint .pt path.
    Return: The checkpoint's config dict (empty if none was saved).
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint.get("config", {})


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
    map_location: str = "cpu",
) -> CheckpointMeta:
    """
    Purpose: Load a checkpoint written by save_checkpoint back into live
        training objects (in place) and return the bookkeeping fields.
    Parameters:
        path: Checkpoint .pt path.
        model: Model to load weights into (required).
        optimizer, scheduler, scaler: Optional -- omit for eval-only loads
            that just need model weights.
        map_location: Passed to torch.load; "cpu" is safe regardless of
            which device the checkpoint was saved from.
    Return: CheckpointMeta with step/epoch/config/val_loss/wandb_run_id.
    """
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    return CheckpointMeta(
        step=checkpoint["step"],
        epoch=checkpoint["epoch"],
        config=checkpoint.get("config", {}),
        val_loss=checkpoint.get("val_loss"),
        wandb_run_id=checkpoint.get("wandb_run_id"),
    )
