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

Multi-GPU: supports DistributedDataParallel across multiple GPUs per
language (2 GPUs/language on this 4-GPU machine), launched via `torchrun`.
This module auto-detects the distributed environment from the standard
RANK/LOCAL_RANK/WORLD_SIZE env vars torchrun sets -- a plain `uv run
<lang>/train/pretrain.py --device cuda:0` invocation (no torchrun) still
works unchanged as a single-process, single-GPU run (WORLD_SIZE=1). DDP is
the right lever for "more GPUs, faster training" here specifically because
this model is compute-bound, not launch-overhead-bound, on an RTX 2080 Ti
(confirmed empirically: doubling the per-GPU micro-batch on a single GPU
did NOT improve throughput -- see TrainConfig's batch_size comment) --
adding a second GPU's actual compute via DDP gives a real, close-to-linear
speedup that a bigger batch on one GPU cannot.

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

import contextlib
import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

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
    Purpose: Training-loop hyperparameters. lr/min_lr/warmup_steps and the
        64-sample target_effective_batch_size are fixed by the assignment
        spec; betas/weight_decay/grad_clip are standard nanoGPT-style
        defaults (not separately specified) chosen for stability at this
        model scale.
    """

    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 2000
    max_steps: int = 15000
    batch_size: int = 32
    target_effective_batch_size: int = 64
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    log_every: int = 20
    eval_every: int = 500
    eval_batches: int = 20
    checkpoint_every: int = 1000
    seed: int = 1337


def compute_grad_accum_steps(train_config: TrainConfig, world_size: int) -> int:
    """
    Purpose: Derive grad_accum_steps so batch_size * grad_accum_steps *
        world_size lands on target_effective_batch_size regardless of how
        many GPUs a given launch uses -- so TrainConfig doesn't need a
        different grad_accum_steps hardcoded per world_size.
    Parameters:
        train_config: Supplies batch_size and target_effective_batch_size.
        world_size: Number of GPUs training this language in parallel (DDP).
    Return: Gradient accumulation steps per optimizer update (int, >= 1).
    """
    return max(1, train_config.target_effective_batch_size // (train_config.batch_size * world_size))


def compute_tokens_per_step(model_config: ModelConfig, train_config: TrainConfig, world_size: int) -> int:
    """
    Purpose: Single source of truth for tokens-per-optimizer-step, used by
        both recommend_max_steps and run_training so their arithmetic can't
        drift apart.
    Parameters:
        model_config: Supplies max_seq_len.
        train_config: Supplies batch_size (grad_accum_steps is derived from it).
        world_size: Number of GPUs training this language in parallel (DDP).
    Return: Tokens consumed per optimizer step (int).
    """
    grad_accum_steps = compute_grad_accum_steps(train_config, world_size)
    return train_config.batch_size * model_config.max_seq_len * grad_accum_steps * world_size


def recommend_max_steps(n_train_tokens: int, model_config: ModelConfig, train_config: TrainConfig, world_size: int = 1, target_epochs: float = 1.0) -> int:
    """
    Purpose: Derive a max_steps budget from measured corpus size rather than
        a hardcoded literal -- targets target_epochs full passes over the
        language's entire binarized training corpus. Deliberately NOT capped
        at a Chinchilla-optimal ~20x-params floor (~530M tokens at this
        model's 26.52M params): both Hindi (588.6M) and Nepali (736.0M)
        already clear that floor at even target_epochs=1, and per explicit
        direction the full corpus should be used every epoch rather than
        stopping early once "enough" tokens have been seen.
    Parameters:
        n_train_tokens: Measured token count of train.bin (from meta.json).
        model_config: Supplies max_seq_len for the tokens/step calculation.
        train_config: Supplies batch_size/target_effective_batch_size for the same.
        world_size: Number of GPUs training this language in parallel (DDP).
        target_epochs: How many full passes over the corpus to budget for.
    Return: Recommended max_steps (int, >= 1).
    """
    tokens_per_step = compute_tokens_per_step(model_config, train_config, world_size)
    return max(1, math.ceil(n_train_tokens * target_epochs / tokens_per_step))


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


def _estimate_val_loss(model: torch.nn.Module, val_data: np.memmap, seq_len: int, batch_size: int, device: str, n_batches: int) -> float:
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
    Purpose: Run (or resume) pretraining for one language's model. Runs as a
        single process on `device` unless launched under torchrun (detected
        via the WORLD_SIZE env var), in which case it participates in a
        DistributedDataParallel group across that many GPUs and `device` is
        overridden by the process's LOCAL_RANK.
    Parameters:
        model_config: Architecture hyperparameters (ModelConfig).
        train_config: Training-loop hyperparameters (TrainConfig).
        data_dir: Directory containing train.bin / val.bin (binarized shards).
        checkpoint_dir: Directory to write step_NNNNNN.pt + latest.pt into.
        log_dir: Directory to write metrics.jsonl + run.log into.
        lang: "hindi" or "nepali" -- used only for the wandb run name/log
            lines, never for any path logic in this module.
        device: e.g. "cuda:0". Ignored (overridden by LOCAL_RANK) when
            running distributed.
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
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_distributed = world_size > 1
    is_main = rank == 0

    if is_distributed:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"

    torch.manual_seed(train_config.seed + rank)
    np.random.seed(train_config.seed + rank)
    # Every step uses the same (batch_size, max_seq_len) shape, the case
    # cudnn's autotuner is built for: it benchmarks candidate algorithms
    # once on the first step and reuses the fastest one for the rest of the
    # run, rather than cudnn's default of picking a reasonable-but-unturned
    # algorithm every time.
    torch.backends.cudnn.benchmark = device.startswith("cuda")

    grad_accum_steps = compute_grad_accum_steps(train_config, world_size)
    tokens_per_step = compute_tokens_per_step(model_config, train_config, world_size)

    if is_main:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
    if is_distributed:
        dist.barrier()

    run_label = lang.upper() if run_variant == "main" else f"{lang.upper()}:{run_variant}"

    train_data = np.memmap(data_dir / "train.bin", dtype=DTYPE, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=DTYPE, mode="r")

    n_train_tokens = len(train_data)
    effective_epochs = train_config.max_steps * tokens_per_step / n_train_tokens
    if is_main:
        print(
            f"[{run_label}] world_size={world_size} train tokens={n_train_tokens:,} "
            f"batch_size(per-gpu)={train_config.batch_size} grad_accum_steps={grad_accum_steps} "
            f"tokens/step={tokens_per_step:,} max_steps={train_config.max_steps:,} -> effective_epochs={effective_epochs:.3f}"
        )

    raw_model = MonolingualDecoderLM(model_config).to(device)
    # fused=True runs the AdamW update as a single fused CUDA kernel instead of
    # looping per-parameter in Python -- a free win at this parameter count,
    # not available on CPU.
    optimizer = torch.optim.AdamW(
        raw_model.parameters(), lr=train_config.lr, betas=train_config.betas, weight_decay=train_config.weight_decay, fused=device.startswith("cuda")
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _lr_lambda_factory(train_config.warmup_steps, train_config.max_steps, train_config.min_lr / train_config.lr)
    )
    scaler = torch.amp.GradScaler(device="cuda" if device.startswith("cuda") else "cpu", enabled=device.startswith("cuda"))

    start_step = 0
    wandb_run_id = None
    resume_message = None
    if resume_from is not None and resume_from.exists():
        # Every rank loads independently from the same shared checkpoint file
        # (ssd_scratch), so optimizer/scheduler state stays consistent across
        # ranks without needing an explicit broadcast -- DDP's constructor
        # (below) additionally broadcasts raw_model's params from rank 0 to
        # every other rank, so even a hypothetically inconsistent load would
        # self-correct for the model weights specifically.
        meta = load_checkpoint(resume_from, raw_model, optimizer, scheduler, scaler, map_location=device)
        start_step = meta.step
        wandb_run_id = meta.wandb_run_id
        resume_message = f"[{run_label}] resumed from {resume_from} at step {start_step}"
        if is_main:
            print(resume_message)

    if is_distributed:
        model = DistributedDataParallel(raw_model, device_ids=[local_rank])
    else:
        model = raw_model

    wandb_run = None
    if use_wandb and is_main:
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
            config={**asdict(model_config), **asdict(train_config), "lang": lang, "run_variant": run_variant, "device": device, "world_size": world_size},
        )
        wandb_run_id = wandb_run.id

    metrics_path = log_dir / "metrics.jsonl"
    run_log_path = log_dir / "run.log"
    run_log = None
    if is_main:
        run_log = open(run_log_path, "a", encoding="utf-8")
        if resume_message is not None:
            run_log.write(resume_message + "\n")
        run_log.write(f"=== [{lang}] run start at step={start_step}, device={device}, world_size={world_size}, max_steps={train_config.max_steps} ===\n")
        run_log.flush()

    start_time = time.time()
    for step in range(start_step, train_config.max_steps):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for micro_step in range(grad_accum_steps):
            x, y = get_batch(train_data, model_config.max_seq_len, train_config.batch_size, device)
            # Only all-reduce gradients on the last micro-step of each accumulation
            # group -- syncing on every micro-step would work but wastes NCCL
            # bandwidth on gradients that are about to be overwritten anyway.
            no_sync = is_distributed and micro_step < grad_accum_steps - 1
            sync_ctx = model.no_sync() if no_sync else contextlib.nullcontext()
            with sync_ctx:
                with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.float16, enabled=device.startswith("cuda")):
                    logits, _ = model(x)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)) / grad_accum_steps
                scaler.scale(loss).backward()
            accum_loss += loss.item()

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), train_config.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if is_distributed:
            # Average the (already per-rank-averaged-over-grad-accum) loss across
            # ranks so the logged number reflects the whole DDP group, not just rank 0.
            loss_tensor = torch.tensor(accum_loss, device=device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            accum_loss = (loss_tensor / world_size).item()

        if is_main and (step % train_config.log_every == 0 or step == train_config.max_steps - 1):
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
            if is_distributed:
                val_loss_tensor = torch.tensor(val_loss, device=device)
                dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)
                val_loss = (val_loss_tensor / world_size).item()
            if is_main:
                record = {"step": step, "val_loss": val_loss}
                with open(metrics_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
                print(f"[{run_label}] step={step} val_loss={val_loss:.4f}")
                if wandb_run is not None:
                    wandb_run.log(record, step=step)

        if is_main and ((step > start_step and step % train_config.checkpoint_every == 0) or step == train_config.max_steps - 1):
            ckpt_path = checkpoint_dir / f"step_{step:06d}.pt"
            save_checkpoint(
                ckpt_path, raw_model, optimizer, scheduler, scaler,
                step=step + 1, epoch=0,
                config={**asdict(model_config), **asdict(train_config), "lang": lang, "world_size": world_size},
                wandb_run_id=wandb_run_id,
            )
            shutil.copyfile(ckpt_path, checkpoint_dir / "latest.pt")
            print(f"[{run_label}] checkpoint saved: {ckpt_path}")

        if is_distributed:
            dist.barrier()

    if is_main:
        run_log.write(f"=== [{lang}] run complete at step={train_config.max_steps} ===\n")
        run_log.close()
        if wandb_run is not None:
            wandb_run.finish()

    if is_distributed:
        dist.destroy_process_group()
