"""
resource_comparison.py (scripts.eval)

Purpose: Cross-language resource-usage comparison (assignment deliverable
item 8) -- wall-clock time, GPU-hours, throughput, peak memory, and
loss-per-GPU-hour, computed from each language's local metrics.jsonl (see
scripts/train/pretrain.py's Logging & Tracking design). Unlike the
per-language eval scripts, this one runs directly (not through a
<lang>/eval/ thin wrapper) since a comparison is inherently cross-language --
mirrors how scripts/processing/phase1_figs.py is invoked directly rather
than per-language.

Usage:
    uv run scripts/eval/resource_comparison.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import json
from dataclasses import dataclass

import torch

from scripts.common.paths import get_repo_root
from scripts.model.transformer import ModelConfig
from scripts.train.pretrain import TrainConfig, compute_tokens_per_step

LANGS = ["hindi", "nepali"]


@dataclass
class ResourceSummary:
    """
    Purpose: One language's resource-usage summary, computed from its
        metrics.jsonl and checkpoint config -- the row rendered into
        report/phase2/figures/resource_comparison.md.
    """

    lang: str
    total_steps: int
    wall_clock_hours: float
    avg_tokens_per_sec: float
    peak_gpu_mem_mb: float
    final_train_loss: float | None
    final_val_loss: float | None
    n_train_tokens: int
    effective_epochs: float
    world_size: int


def _read_checkpoint_config(checkpoint_dir: Path) -> dict:
    """
    Purpose: Read latest.pt's saved config dict -- source of both world_size
        (so "GPU-hours" can be wall_clock_hours * world_size rather than
        silently assuming 1, which understates true compute cost for a
        multi-GPU DDP run) and the batch/grad-accum fields needed to
        recompute tokens_per_step the same way training itself did.
    Parameters:
        checkpoint_dir: <lang>/train/checkpoints/.
    Return: The checkpoint's config dict (empty if no checkpoint exists yet).
    """
    latest_path = checkpoint_dir / "latest.pt"
    if not latest_path.exists():
        return {}
    checkpoint = torch.load(latest_path, map_location="cpu", weights_only=False)
    return checkpoint.get("config", {})


def _wall_clock_hours_across_segments(train_records: list[dict]) -> float:
    """
    Purpose: Sum wall-clock time across every process segment a run went
        through, not just the single largest wall_clock_s value. Each
        process (the original launch, and any --resume-from relaunch after
        an interruption) resets its own elapsed-time counter to ~0 at
        start, so metrics.jsonl's wall_clock_s field is only monotonically
        increasing *within* one process's records -- a plain max() over the
        whole file silently picks up just one segment's peak (usually the
        first, interrupted one) and drops every other segment's time
        entirely, understating true wall-clock cost for any run that was
        ever interrupted and resumed.
    Parameters:
        train_records: metrics.jsonl records with a "train_loss" key, in
            file order (== chronological order, since it's append-only).
    Return: Total wall-clock hours summed across all segments.
    """
    total_seconds = 0.0
    segment_peak = 0.0
    prev_wall_clock_s = None
    for r in train_records:
        wall_clock_s = r.get("wall_clock_s", 0.0)
        if prev_wall_clock_s is not None and wall_clock_s < prev_wall_clock_s:
            total_seconds += segment_peak
            segment_peak = 0.0
        segment_peak = max(segment_peak, wall_clock_s)
        prev_wall_clock_s = wall_clock_s
    total_seconds += segment_peak
    return total_seconds / 3600


def _load_metrics(metrics_path: Path) -> list[dict]:
    """
    Purpose: Read a metrics.jsonl file into a list of records, in file
        (chronological) order.
    Parameters:
        metrics_path: Path to <lang>/train/logs/metrics.jsonl.
    Return: List of parsed JSON records (empty if the file doesn't exist).
    """
    if not metrics_path.exists():
        return []
    with open(metrics_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize_language(lang: str, repo_root: Path) -> ResourceSummary | None:
    """
    Purpose: Build a ResourceSummary for one language from its
        train/logs/metrics.jsonl and data/binarized/meta.json.
    Parameters:
        lang: "hindi" or "nepali".
        repo_root: Repository root.
    Return: ResourceSummary, or None if metrics.jsonl doesn't exist yet
        (training hasn't been run).
    """
    metrics_path = repo_root / lang / "train" / "logs" / "metrics.jsonl"
    records = _load_metrics(metrics_path)
    if not records:
        return None

    train_records = [r for r in records if "train_loss" in r]
    val_records = [r for r in records if "val_loss" in r]

    total_steps = max(r["step"] for r in train_records) + 1 if train_records else 0
    wall_clock_hours = _wall_clock_hours_across_segments(train_records)
    avg_tokens_per_sec = (
        sum(r["tokens_per_sec"] for r in train_records) / len(train_records) if train_records else 0.0
    )
    peak_gpu_mem_mb = max((r.get("gpu_mem_mb", 0) for r in train_records), default=0.0)
    final_train_loss = train_records[-1]["train_loss"] if train_records else None
    final_val_loss = val_records[-1]["val_loss"] if val_records else None

    config = _read_checkpoint_config(repo_root / lang / "train" / "checkpoints")
    world_size = config.get("world_size", 1)

    meta_path = repo_root / lang / "data" / "binarized" / "meta.json"
    n_train_tokens = 0
    effective_epochs = 0.0
    if meta_path.exists() and config:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        n_train_tokens = meta["splits"]["train"]["n_tokens"]
        if total_steps > 0 and n_train_tokens > 0:
            # total_steps (from the checkpoint's own step counter) is correct
            # across a resume, unlike deriving "tokens seen" from the last
            # metrics.jsonl record's tokens_per_sec * wall_clock_s -- those
            # both reset when a process resumes, so that trick silently
            # recovers only the *resumed segment's* tokens, not the true total.
            model_config = ModelConfig(**{k: v for k, v in config.items() if k in ModelConfig.__dataclass_fields__})
            train_config = TrainConfig(**{k: v for k, v in config.items() if k in TrainConfig.__dataclass_fields__})
            tokens_per_step = compute_tokens_per_step(model_config, train_config, world_size)
            effective_epochs = (total_steps * tokens_per_step) / n_train_tokens

    return ResourceSummary(
        lang=lang,
        total_steps=total_steps,
        wall_clock_hours=wall_clock_hours,
        avg_tokens_per_sec=avg_tokens_per_sec,
        peak_gpu_mem_mb=peak_gpu_mem_mb,
        final_train_loss=final_train_loss,
        final_val_loss=final_val_loss,
        n_train_tokens=n_train_tokens,
        effective_epochs=effective_epochs,
        world_size=world_size,
    )


def render_comparison_table(summaries: list[ResourceSummary]) -> str:
    """
    Purpose: Render a markdown comparison table from per-language summaries,
        for report/phase2/figures/resource_comparison.md.
    Parameters:
        summaries: One ResourceSummary per language, in the order they
            should appear as table columns.
    Return: Full markdown table as a string.
    """
    header = "| Metric | " + " | ".join(s.lang.capitalize() for s in summaries) + " |"
    sep = "|---" * (len(summaries) + 1) + "|"
    rows = [
        ("Total steps", lambda s: f"{s.total_steps:,}"),
        ("GPUs used (DDP world size)", lambda s: f"{s.world_size}"),
        ("Wall-clock (hours)", lambda s: f"{s.wall_clock_hours:.2f}"),
        ("GPU-hours", lambda s: f"{s.wall_clock_hours * s.world_size:.2f}"),
        ("Avg tokens/sec (aggregate)", lambda s: f"{s.avg_tokens_per_sec:,.0f}"),
        ("Peak GPU memory (MB, per GPU)", lambda s: f"{s.peak_gpu_mem_mb:,.0f}"),
        ("Train corpus tokens", lambda s: f"{s.n_train_tokens:,}"),
        ("Effective epochs run", lambda s: f"{s.effective_epochs:.3f}"),
        ("Final train loss", lambda s: f"{s.final_train_loss:.4f}" if s.final_train_loss is not None else "n/a"),
        ("Final val loss", lambda s: f"{s.final_val_loss:.4f}" if s.final_val_loss is not None else "n/a"),
        (
            "Loss / GPU-hour",
            lambda s: f"{(s.final_train_loss / (s.wall_clock_hours * s.world_size)):.4f}" if s.final_train_loss is not None and s.wall_clock_hours > 0 else "n/a",
        ),
    ]
    lines = [header, sep]
    for label, fn in rows:
        lines.append(f"| {label} | " + " | ".join(fn(s) for s in summaries) + " |")
    return "\n".join(lines)


def main() -> None:
    repo_root = get_repo_root()
    summaries = []
    for lang in LANGS:
        summary = summarize_language(lang, repo_root)
        if summary is None:
            print(f"[{lang.upper()}] no metrics.jsonl found yet -- run pretraining first (see pipelines/phase2.sh --launch-training).")
            continue
        summaries.append(summary)
        print(f"[{lang.upper()}] steps={summary.total_steps:,} wall_clock={summary.wall_clock_hours:.2f}h tok/s={summary.avg_tokens_per_sec:,.0f}")

    if len(summaries) < 2:
        print("Resource comparison needs both languages' metrics.jsonl -- skipping table/figure until both have trained.")
        return

    table_md = render_comparison_table(summaries)
    out_dir = repo_root / "report" / "phase2" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "resource_comparison.md").write_text(table_md + "\n", encoding="utf-8")
    print(f"Resource comparison table written to {out_dir / 'resource_comparison.md'}")


if __name__ == "__main__":
    main()
