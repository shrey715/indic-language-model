"""
pretrain.py (scripts.train)

Purpose: Shared AdamW + cosine-warmup pretraining loop for
MonolingualDecoderLM, used by both languages' thin wrapper entry points
(<lang>/train/pretrain.py). Takes all paths/config as explicit arguments --
no LANG constant or hardcoded path lives here, only in the wrappers -- so
this module has zero language-specific knowledge and both languages' runs
are fully independent processes with independent weights/optimizer
state/checkpoints.

Logging is dual, not wandb-only (see report/phase2/report.tex's Training
Methodology section for why): a wandb run per language for live monitoring,
plus a local append-only structured log (<lang>/train/logs/metrics.jsonl)
and human-readable progress log (<lang>/train/logs/run.log) that are the
actual reproducible artifacts the report and phase2_figs.py read from --
never re-derive reported numbers from the wandb dashboard by hand.

Mixed precision uses fp16 autocast + GradScaler, not bf16: the target GPUs
(RTX 2080 Ti, Turing architecture) have fast fp16 tensor cores but weak/no
native bf16 support.

Usage:
    from scripts.train.pretrain import TrainConfig, run_training
    run_training(model_config, train_config, data_dir=..., checkpoint_dir=...,
                 log_dir=..., lang="hindi", device="cuda:0")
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
import shutil
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from scripts.common.checkpoint import load_checkpoint, save_checkpoint
from scripts.model.transformer import ModelConfig, MonolingualDecoderLM
from scripts.train.dataset import DTYPE, get_batch

WANDB_PROJECT = "indic-language-models"
WANDB_GROUP = "phase2-pretrain"


def _load_wandb_api_key_from_env_local(repo_root: Path) -> None:
    """
    Purpose: Best-effort read WANDB_API_KEY out of .env.local by simple line
        parsing and export it into os.environ, so a detached (nohup)
        training run authenticates without any interactive prompt -- no
        python-dotenv dependency exists in this project; mirrors
        scripts/publish/push_to_hf.py's load_hf_token for HF_TOKEN. Silent
        no-op if .env.local or the key isn't present: wandb.init() still
        runs and surfaces its own auth error/prompt in that case, and
        --no-wandb remains available as a fallback.
    Parameters:
        repo_root: Repository root path.
    Return: None.
    """
    env_path = repo_root / ".env.local"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("WANDB_API_KEY="):
            key = line.split("=", 1)[1].strip()
            if key:
                os.environ["WANDB_API_KEY"] = key
            return


@dataclass
class TrainConfig:
    """
    Purpose: Training-loop hyperparameters. lr/min_lr/warmup_steps/batch_size
        are fixed by the assignment spec; betas/weight_decay/grad_clip are
        standard nanoGPT-style defaults (not separately specified) chosen
        for stability at this model scale.
    """

    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 2000
    max_steps: int = 15000  # overridden per-language from measured token counts, see <lang>/configs/config.py
    # Effective batch size is batch_size * grad_accum_steps = 64, per the assignment spec.
    # A single 64-sample forward pass at seq_len=512 OOMs an 11GB RTX 2080 Ti: full
    # self-attention scores are (B, h, T, T), which scales as O(B * T^2) -- at B=64,
    # T=512, that's ~512MB/layer even in fp16, and 6 layers' worth of activations must
    # stay live for backprop (no gradient checkpointing here). Tried 16x4 (~3.5GB) vs.
    # 32x2 (~6.7GB) empirically: 32 was NOT faster -- ~85-93k tok/s vs. 16's ~96-97k
    # tok/s on both GPUs, consistently. This model is small enough that the 2080 Ti is
    # compute-bound, not launch-overhead-bound, so a bigger micro-batch just burns
    # memory for no throughput gain. 16x4 wins on both speed and safety margin for a
    # multi-hour unattended run (periodic eval batches, memory fragmentation).
    batch_size: int = 16
    grad_accum_steps: int = 4
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    log_every: int = 20
    eval_every: int = 500
    eval_batches: int = 20
    checkpoint_every: int = 1000
    seed: int = 1337


def recommend_max_steps(n_train_tokens: int, model_config: ModelConfig, train_config: TrainConfig) -> int:
    """
    Purpose: Derive a max_steps budget from measured corpus size rather than
        a hardcoded literal -- targets roughly one full pass over the
        language's entire binarized training corpus. Deliberately NOT capped
        at a Chinchilla-optimal ~20x-params floor (~530M tokens at this
        model's 26.52M params): both Hindi (588.6M) and Nepali (736.0M)
        already clear that floor, and per explicit direction the full
        corpus should be used rather than stopping early once "enough"
        tokens have been seen -- there's no reason to leave real, already-
        cleaned data unused when it's sitting right there.
    Parameters:
        n_train_tokens: Measured token count of train.bin (from meta.json).
        model_config: Supplies max_seq_len for the tokens/step calculation.
        train_config: Supplies batch_size/grad_accum_steps for the same.
    Return: Recommended max_steps (int, >= 1).
    """
    tokens_per_step = train_config.batch_size * model_config.max_seq_len * train_config.grad_accum_steps
    return max(1, math.ceil(n_train_tokens / tokens_per_step))


def _lr_lambda_factory(warmup_steps: int, max_steps: int, min_lr_ratio: float):
    """
    Purpose: Build the LambdaLR multiplier function for linear warmup
        followed by cosine decay to min_lr_ratio * peak_lr, held constant
        past max_steps.
    """

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        if step >= max_steps:
            return min_lr_ratio
        decay_ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return min_lr_ratio + coeff * (1.0 - min_lr_ratio)

    return lr_lambda


def _estimate_val_loss(model: MonolingualDecoderLM, val_data: np.memmap, seq_len: int, batch_size: int, device: str, n_batches: int) -> float:
    """
    Purpose: Average cross-entropy loss over n_batches random val windows,
        for periodic logging (not a full-corpus pass -- that's eval_lm.py's job).
    """
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = get_batch(val_data, seq_len, batch_size, device)
            logits, _ = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def run_training(
    model_config: ModelConfig,
    train_config: TrainConfig,
    data_dir: Path,
    checkpoint_dir: Path,
    log_dir: Path,
    lang: str,
    device: str,
    resume_from: Path | None = None,
    use_wandb: bool = True,
    run_variant: str = "main",
) -> None:
    """
    Purpose: Run (or resume) pretraining for one language's model.
    Parameters:
        model_config: Architecture hyperparameters (ModelConfig).
        train_config: Training-loop hyperparameters (TrainConfig).
        data_dir: Directory containing train.bin / val.bin (binarized shards).
        checkpoint_dir: Directory to write step_NNNNNN.pt + latest.pt into.
        log_dir: Directory to write metrics.jsonl + run.log into.
        lang: "hindi" or "nepali" -- used only for the wandb run name/log
            lines, never for any path logic in this module.
        device: e.g. "cuda:0".
        resume_from: If set, resume model/optimizer/scheduler/scaler/step
            state from this checkpoint path.
        use_wandb: Set False for smoke tests that shouldn't create a wandb run.
        run_variant: "main" or "no_pos_emb" (the bonus ablation) -- labels
            the wandb run name/tags so the two variants (which otherwise
            share lang, project, and group) never collide or get confused
            in the dashboard. checkpoint_dir/log_dir are already physically
            separate per variant (see <lang>/train/pretrain.py), so this
            only affects wandb labeling, not any path.
    Return: None.
    """
    torch.manual_seed(train_config.seed)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Distinguishes the bonus no-pos-emb ablation from the main run in every
    # printed/logged line -- checkpoint_dir/log_dir are already separate
    # directories per variant, but nohup logs for both variants of the same
    # language can still end up tailed side by side.
    run_label = lang.upper() if run_variant == "main" else f"{lang.upper()}:{run_variant}"

    train_data = np.memmap(data_dir / "train.bin", dtype=DTYPE, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=DTYPE, mode="r")

    n_train_tokens = len(train_data)
    tokens_per_step = train_config.batch_size * model_config.max_seq_len * train_config.grad_accum_steps
    effective_epochs = train_config.max_steps * tokens_per_step / n_train_tokens
    print(
        f"[{run_label}] train tokens={n_train_tokens:,} tokens/step={tokens_per_step:,} "
        f"max_steps={train_config.max_steps:,} -> effective_epochs={effective_epochs:.3f}"
    )

    model = MonolingualDecoderLM(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.lr, betas=train_config.betas, weight_decay=train_config.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _lr_lambda_factory(train_config.warmup_steps, train_config.max_steps, train_config.min_lr / train_config.lr)
    )
    scaler = torch.amp.GradScaler(device="cuda" if device.startswith("cuda") else "cpu", enabled=device.startswith("cuda"))

    start_step = 0
    wandb_run_id = None
    resume_message = None
    if resume_from is not None and resume_from.exists():
        meta = load_checkpoint(resume_from, model, optimizer, scheduler, scaler, map_location=device)
        start_step = meta.step
        wandb_run_id = meta.wandb_run_id
        resume_message = f"[{run_label}] resumed from {resume_from} at step {start_step}"
        print(resume_message)

    wandb_run = None
    if use_wandb:
        import wandb

        if "WANDB_API_KEY" not in os.environ:
            _load_wandb_api_key_from_env_local(_repo_root)

        wandb_run = wandb.init(
            project=WANDB_PROJECT,
            group=WANDB_GROUP,
            name=f"{lang}-{run_variant}",
            tags=[lang, run_variant],
            id=wandb_run_id,
            resume="allow" if wandb_run_id else None,
            config={**asdict(model_config), **asdict(train_config), "lang": lang, "run_variant": run_variant, "device": device},
        )
        wandb_run_id = wandb_run.id

    metrics_path = log_dir / "metrics.jsonl"
    run_log_path = log_dir / "run.log"
    run_log = open(run_log_path, "a", encoding="utf-8")
    if resume_message is not None:
        run_log.write(resume_message + "\n")
    run_log.write(f"=== [{lang}] run start at step={start_step}, device={device}, max_steps={train_config.max_steps} ===\n")
    run_log.flush()

    start_time = time.time()
    for step in range(start_step, train_config.max_steps):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(train_config.grad_accum_steps):
            x, y = get_batch(train_data, model_config.max_seq_len, train_config.batch_size, device)
            with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.float16, enabled=device.startswith("cuda")):
                logits, _ = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)) / train_config.grad_accum_steps
            scaler.scale(loss).backward()
            accum_loss += loss.item()

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if step % train_config.log_every == 0 or step == train_config.max_steps - 1:
            elapsed = time.time() - start_time
            tokens_seen = (step - start_step + 1) * tokens_per_step
            tokens_per_sec = tokens_seen / max(elapsed, 1e-6)
            gpu_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.startswith("cuda") else 0.0
            record = {
                "step": step,
                "train_loss": accum_loss,
                "lr": scheduler.get_last_lr()[0],
                "grad_norm": float(grad_norm),
                "tokens_per_sec": tokens_per_sec,
                "gpu_mem_mb": gpu_mem_mb,
                "wall_clock_s": elapsed,
            }
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            line = f"[{run_label}] step={step} loss={accum_loss:.4f} lr={record['lr']:.2e} tok/s={tokens_per_sec:.0f} gpu_mem={gpu_mem_mb:.0f}MB"
            print(line)
            run_log.write(line + "\n")
            run_log.flush()
            if wandb_run is not None:
                wandb_run.log(record, step=step)

        if step % train_config.eval_every == 0 and step > start_step:
            val_loss = _estimate_val_loss(model, val_data, model_config.max_seq_len, train_config.batch_size, device, train_config.eval_batches)
            record = {"step": step, "val_loss": val_loss}
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            print(f"[{run_label}] step={step} val_loss={val_loss:.4f}")
            if wandb_run is not None:
                wandb_run.log(record, step=step)

        if (step > start_step and step % train_config.checkpoint_every == 0) or step == train_config.max_steps - 1:
            ckpt_path = checkpoint_dir / f"step_{step:06d}.pt"
            save_checkpoint(
                ckpt_path, model, optimizer, scheduler, scaler,
                step=step + 1, epoch=0,
                config={**asdict(model_config), **asdict(train_config), "lang": lang},
                wandb_run_id=wandb_run_id,
            )
            shutil.copyfile(ckpt_path, checkpoint_dir / "latest.pt")
            print(f"[{run_label}] checkpoint saved: {ckpt_path}")

    run_log.write(f"=== [{lang}] run complete at step={train_config.max_steps} ===\n")
    run_log.close()
    if wandb_run is not None:
        wandb_run.finish()
