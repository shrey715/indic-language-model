"""
test_pretrain.py (scripts.train)

Purpose: End-to-end checkpoint save/resume round-trip through the actual
training loop (scripts/common/test_checkpoint.py covers the same round-trip
at the lower-level utility function). Runs on CPU with a tiny model and a
few steps -- fast, no GPU or real corpus required.

Usage:
    uv run pytest scripts/train/test_pretrain.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import json

import numpy as np

from scripts.model.transformer import ModelConfig
from scripts.train.dataset import DTYPE
from scripts.train.pretrain import TrainConfig, run_training

TINY_MODEL_CONFIG = ModelConfig(vocab_size=32, max_seq_len=8, d_model=8, n_heads=2, n_layers=1, d_ff=16, dropout=0.0)


def _write_fake_shards(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        arr = rng.integers(0, TINY_MODEL_CONFIG.vocab_size, size=2000).astype(DTYPE)
        arr.tofile(data_dir / f"{split}.bin")


def test_checkpoint_save_resume_roundtrip(tmp_path: Path):
    """
    Purpose: Train a tiny model for a few steps, interrupt, resume from the
        saved checkpoint, and confirm training continues cleanly to
        max_steps with both metrics.jsonl and the final checkpoint present
        -- the property that makes multi-hour detached training runs safe
        to interrupt and resume (see scripts/train/pretrain.py's Logging &
        Tracking design).
    """
    data_dir = tmp_path / "data"
    _write_fake_shards(data_dir)
    checkpoint_dir = tmp_path / "checkpoints"
    log_dir = tmp_path / "logs"

    train_config = TrainConfig(
        lr=1e-3, min_lr=1e-4, warmup_steps=1, max_steps=2, batch_size=4,
        log_every=1, eval_every=1, eval_batches=2, checkpoint_every=1,
    )
    run_training(
        TINY_MODEL_CONFIG, train_config, data_dir=data_dir, checkpoint_dir=checkpoint_dir,
        log_dir=log_dir, lang="testlang", device="cpu", use_wandb=False,
    )
    assert (checkpoint_dir / "latest.pt").exists()

    train_config_resumed = TrainConfig(
        lr=1e-3, min_lr=1e-4, warmup_steps=1, max_steps=4, batch_size=4,
        log_every=1, eval_every=1, eval_batches=2, checkpoint_every=1,
    )
    run_training(
        TINY_MODEL_CONFIG, train_config_resumed, data_dir=data_dir, checkpoint_dir=checkpoint_dir,
        log_dir=log_dir, lang="testlang", device="cpu", resume_from=checkpoint_dir / "latest.pt", use_wandb=False,
    )

    final_ckpt = checkpoint_dir / f"step_{train_config_resumed.max_steps - 1:06d}.pt"
    assert final_ckpt.exists()
    assert (checkpoint_dir / "latest.pt").exists()

    metrics_lines = (log_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    steps_logged = {json.loads(line)["step"] for line in metrics_lines}
    assert 0 in steps_logged  # from the first (interrupted) run
    assert train_config_resumed.max_steps - 1 in steps_logged  # from the resumed run reaching completion

    run_log_text = (log_dir / "run.log").read_text(encoding="utf-8")
    assert "resumed from" in run_log_text
    assert run_log_text.count("run complete") == 2  # once per run_training() call above
