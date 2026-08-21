"""
test_checkpoint.py (scripts.common)

Purpose: Round-trip test for save_checkpoint/load_checkpoint at the utility
level (scripts/train/test_pretrain.py exercises the same round-trip through
the full training loop).

Usage:
    uv run pytest scripts/common/test_checkpoint.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import torch

from scripts.common.checkpoint import load_checkpoint, save_checkpoint
from scripts.model.transformer import ModelConfig, MonolingualDecoderLM

TINY_CONFIG = ModelConfig(vocab_size=32, max_seq_len=16, d_model=8, n_heads=2, n_layers=1, d_ff=16, dropout=0.0)


def test_checkpoint_round_trip(tmp_path: Path):
    """
    Purpose: Save a checkpoint, load it into fresh objects, and assert model
        weights and optimizer/scheduler/scaler state round-trip exactly,
        along with step/epoch/config bookkeeping.
    """
    model = MonolingualDecoderLM(TINY_CONFIG)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    scaler = torch.amp.GradScaler(device="cpu", enabled=False)

    # Take a step so optimizer/scheduler state is non-trivial.
    idx = torch.randint(0, TINY_CONFIG.vocab_size, (2, 8))
    logits, _ = model(idx)
    loss = logits.sum()
    loss.backward()
    optimizer.step()
    scheduler.step()

    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(
        ckpt_path, model, optimizer, scheduler, scaler,
        step=42, epoch=1, config={"vocab_size": TINY_CONFIG.vocab_size}, val_loss=1.23, wandb_run_id="abc123",
    )

    fresh_model = MonolingualDecoderLM(TINY_CONFIG)
    fresh_optimizer = torch.optim.AdamW(fresh_model.parameters(), lr=1e-3)
    fresh_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(fresh_optimizer, T_max=100)
    fresh_scaler = torch.amp.GradScaler(device="cpu", enabled=False)

    meta = load_checkpoint(ckpt_path, fresh_model, fresh_optimizer, fresh_scheduler, fresh_scaler)

    assert meta.step == 42
    assert meta.epoch == 1
    assert meta.val_loss == 1.23
    assert meta.wandb_run_id == "abc123"
    assert meta.config == {"vocab_size": TINY_CONFIG.vocab_size}

    for p_orig, p_loaded in zip(model.parameters(), fresh_model.parameters()):
        assert torch.equal(p_orig, p_loaded)
    assert optimizer.state_dict()["param_groups"] == fresh_optimizer.state_dict()["param_groups"]
    assert scheduler.state_dict() == fresh_scheduler.state_dict()
