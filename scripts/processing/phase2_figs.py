"""
phase2_figs.py (scripts.processing)

Purpose: Generate Phase 2 report figures from real pipeline output --
per-language loss curves (from <lang>/train/logs/metrics.jsonl) and a
cross-language PPL/BPB comparison bar chart (from <lang>/eval/results.json)
-- mirroring phase1_figs.py's "compute live from real output, don't assert"
convention. Run as the last step of pipelines/phase2.sh --post-training,
after both languages have trained and been evaluated.

Usage:
    uv run scripts/processing/phase2_figs.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import json

import matplotlib.pyplot as plt

from scripts.common.paths import get_repo_root

LANGS = ["hindi", "nepali"]


def _load_metrics(metrics_path: Path) -> list[dict]:
    if not metrics_path.exists():
        return []
    with open(metrics_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def plot_loss_curves(repo_root: Path, out_dir: Path) -> None:
    """
    Purpose: One figure with train-loss (and val-loss, if logged) vs. step
        for each language, side by side.
    """
    fig, axes = plt.subplots(1, len(LANGS), figsize=(7 * len(LANGS), 5), sharey=False)
    if len(LANGS) == 1:
        axes = [axes]

    any_data = False
    for ax, lang in zip(axes, LANGS):
        records = _load_metrics(repo_root / lang / "train" / "logs" / "metrics.jsonl")
        train_records = [r for r in records if "train_loss" in r]
        val_records = [r for r in records if "val_loss" in r]
        if train_records:
            any_data = True
            ax.plot([r["step"] for r in train_records], [r["train_loss"] for r in train_records], label="train loss", linewidth=1)
        if val_records:
            ax.plot([r["step"] for r in val_records], [r["val_loss"] for r in val_records], label="val loss", linewidth=2, marker="o", markersize=3)
        ax.set_title(f"{lang.capitalize()} training loss")
        ax.set_xlabel("step")
        ax.set_ylabel("cross-entropy loss (nats)")
        ax.legend()

    if not any_data:
        print("No metrics.jsonl data found for either language yet -- skipping loss-curve figure.")
        plt.close(fig)
        return

    fig.tight_layout()
    out_path = out_dir / "loss_curves.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Loss curves written to {out_path}")


def plot_ppl_bpb_comparison(repo_root: Path, out_dir: Path) -> None:
    """
    Purpose: Bar chart comparing final test-split PPL and BPB across
        languages, read from <lang>/eval/results.json (written by
        <lang>/eval/run_eval.py).
    """
    ppl_values, bpb_values, present_langs = [], [], []
    for lang in LANGS:
        results_path = repo_root / lang / "eval" / "results.json"
        if not results_path.exists():
            continue
        results = json.loads(results_path.read_text(encoding="utf-8"))
        test_result = results.get("test")
        if not test_result:
            continue
        present_langs.append(lang.capitalize())
        ppl_values.append(test_result["ppl"])
        bpb_values.append(test_result["bpb"])

    if not present_langs:
        print("No eval/results.json found for either language yet -- skipping PPL/BPB comparison figure.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.bar(present_langs, ppl_values, color="#4C72B0")
    ax1.set_title("Test-set Perplexity")
    ax1.set_ylabel("PPL")
    ax2.bar(present_langs, bpb_values, color="#DD8452")
    ax2.set_title("Test-set Bits-per-Byte")
    ax2.set_ylabel("BPB")

    fig.tight_layout()
    out_path = out_dir / "ppl_bpb_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"PPL/BPB comparison written to {out_path}")


def main() -> None:
    repo_root = get_repo_root()
    out_dir = repo_root / "report" / "phase2" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_loss_curves(repo_root, out_dir)
    plot_ppl_bpb_comparison(repo_root, out_dir)


if __name__ == "__main__":
    main()
