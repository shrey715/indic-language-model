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
import pandas as pd
import seaborn as sns

from scripts.common.paths import get_repo_root

LANGS = ["hindi", "nepali"]
PALETTE = {"hindi": "#c0392b", "nepali": "#2471a3"}  # matches scripts/processing/phase1_figs.py's language palette

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)


def _load_metrics(metrics_path: Path) -> list[dict]:
    """
    Purpose: Read a metrics.jsonl file into a list of records, in file
        (chronological) order.
    Parameters:
        metrics_path: Path to <lang>/train/logs*/metrics.jsonl.
    Return: List of parsed JSON records (empty if the file doesn't exist).
    """
    if not metrics_path.exists():
        return []
    with open(metrics_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def plot_loss_curves(repo_root: Path, out_dir: Path) -> None:
    """
    Purpose: One figure with train-loss (and val-loss, if logged) vs. step
        for each language, side by side. Train loss is drawn thin/translucent
        (a noisy per-step signal) with val loss bold and marked on top (the
        cleaner signal) -- both in the language's own color from PALETTE, so
        the distinction reads as train-vs-val within a panel while the color
        stays consistent with every other figure in the report.
    Parameters:
        repo_root: Repository root path.
        out_dir: Destination directory for the figure (created if needed).
    Return: None (writes loss_curves.png, or prints and returns early if
        neither language has metrics.jsonl data yet).
    """
    any_data = False
    frames = {}
    for lang in LANGS:
        records = _load_metrics(repo_root / lang / "train" / "logs" / "metrics.jsonl")
        rows = [{"step": r["step"], "loss": r["train_loss"], "split": "train loss"} for r in records if "train_loss" in r]
        rows += [{"step": r["step"], "loss": r["val_loss"], "split": "val loss"} for r in records if "val_loss" in r]
        frames[lang] = pd.DataFrame(rows)
        any_data = any_data or bool(rows)

    if not any_data:
        print("No metrics.jsonl data found for either language yet -- skipping loss-curve figure.")
        return

    fig, axes = plt.subplots(1, len(LANGS), figsize=(7 * len(LANGS), 5), sharey=False)
    if len(LANGS) == 1:
        axes = [axes]

    for ax, lang in zip(axes, LANGS):
        df = frames[lang]
        train_df = df[df["split"] == "train loss"]
        val_df = df[df["split"] == "val loss"]
        if not train_df.empty:
            sns.lineplot(data=train_df, x="step", y="loss", ax=ax, color=PALETTE[lang], linewidth=1, alpha=0.6, label="train loss")
        if not val_df.empty:
            sns.lineplot(data=val_df, x="step", y="loss", ax=ax, color=PALETTE[lang], linewidth=2.2, marker="o", markersize=4, label="val loss")
        ax.set_title(f"{lang.capitalize()} training loss")
        ax.set_xlabel("step")
        ax.set_ylabel("cross-entropy loss (nats)")
        ax.legend(frameon=True)

    sns.despine(fig)
    fig.tight_layout()
    out_path = out_dir / "loss_curves.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Loss curves written to {out_path}")


def plot_ppl_bpb_comparison(repo_root: Path, out_dir: Path) -> None:
    """
    Purpose: Bar chart comparing final test-split PPL and BPB across
        languages, read from <lang>/eval/results.json (written by
        <lang>/eval/run_eval.py). Bars use each language's own color from
        PALETTE (consistent with every other figure in the report) and are
        value-labeled directly above each bar.
    """
    rows = []
    for lang in LANGS:
        results_path = repo_root / lang / "eval" / "results.json"
        if not results_path.exists():
            continue
        results = json.loads(results_path.read_text(encoding="utf-8"))
        test_result = results.get("test")
        if not test_result:
            continue
        rows.append({"lang": lang.capitalize(), "metric": "PPL", "value": test_result["ppl"]})
        rows.append({"lang": lang.capitalize(), "metric": "BPB", "value": test_result["bpb"]})

    if not rows:
        print("No eval/results.json found for either language yet -- skipping PPL/BPB comparison figure.")
        return

    df = pd.DataFrame(rows)
    palette = {lang.capitalize(): color for lang, color in PALETTE.items()}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, metric, title in [(ax1, "PPL", "Test-set Perplexity"), (ax2, "BPB", "Test-set Bits-per-Byte")]:
        sub = df[df["metric"] == metric]
        sns.barplot(data=sub, x="lang", y="value", hue="lang", palette=palette, ax=ax, legend=False, width=0.5)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", padding=3)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel(metric)
        ax.margins(y=0.12)  # headroom so bar_label text doesn't clip the top

    sns.despine(fig)
    fig.tight_layout()
    out_path = out_dir / "ppl_bpb_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"PPL/BPB comparison written to {out_path}")


def plot_nope_ablation_loss_curves(repo_root: Path, out_dir: Path) -> None:
    """
    Purpose: One figure with the main run's train loss vs. the bonus
        no-positional-embedding ablation's train loss, side by side per
        language, over the ablation's shorter (1-epoch) step range only --
        the main run's full 4-epoch curve would otherwise dwarf the
        comparison window. Main is drawn translucent/thin (it's the
        longer, already-shown-elsewhere curve) with NoPE bold on top, both
        in the language's PALETTE color; a black dashed line marks the
        step NoPE ended at, the point the bonus section's 3-way checkpoint
        comparison (NoPE-final vs. main-at-the-same-step vs. main-final)
        is drawn from.
    """
    any_data = False
    fig, axes = plt.subplots(1, len(LANGS), figsize=(7 * len(LANGS), 5), sharey=False)
    if len(LANGS) == 1:
        axes = [axes]

    for ax, lang in zip(axes, LANGS):
        nope_records = _load_metrics(repo_root / lang / "train" / "logs_no_pos_emb" / "metrics.jsonl")
        nope_train = [r for r in nope_records if "train_loss" in r]
        if not nope_train:
            ax.set_title(f"{lang.capitalize()}: no NoPE ablation data")
            continue
        any_data = True
        nope_max_step = max(r["step"] for r in nope_train)

        main_records = _load_metrics(repo_root / lang / "train" / "logs" / "metrics.jsonl")
        main_train = [r for r in main_records if "train_loss" in r and r["step"] <= nope_max_step]

        main_df = pd.DataFrame(main_train)
        nope_df = pd.DataFrame(nope_train)
        if not main_df.empty:
            sns.lineplot(data=main_df, x="step", y="train_loss", ax=ax, color=PALETTE[lang], linewidth=1, alpha=0.5, label="main (with pos. emb.)")
        sns.lineplot(data=nope_df, x="step", y="train_loss", ax=ax, color=PALETTE[lang], linewidth=2, linestyle="--", label="NoPE ablation")
        ax.axvline(nope_max_step, color="black", linewidth=0.8, linestyle=":", alpha=0.6)
        ax.set_title(f"{lang.capitalize()}: main vs. NoPE ablation")
        ax.set_xlabel("step")
        ax.set_ylabel("train cross-entropy loss (nats)")
        ax.legend(frameon=True)

    if not any_data:
        print("No NoPE ablation metrics.jsonl data found for either language -- skipping NoPE loss-curve figure.")
        plt.close(fig)
        return

    sns.despine(fig)
    fig.tight_layout()
    out_path = out_dir / "nope_ablation_loss_curves.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"NoPE ablation loss curves written to {out_path}")


def main() -> None:
    repo_root = get_repo_root()
    out_dir = repo_root / "report" / "phase2" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_loss_curves(repo_root, out_dir)
    plot_ppl_bpb_comparison(repo_root, out_dir)
    plot_nope_ablation_loss_curves(repo_root, out_dir)


if __name__ == "__main__":
    main()
