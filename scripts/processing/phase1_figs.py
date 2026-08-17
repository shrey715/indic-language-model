"""
phase1_figs.py (scripts.processing)

Purpose: Generate the plots, tables, and visualizations that inform the
Phase 1 report -- written to report/phase1/figures/ -- directly from this
project's own real output artifacts (pipeline_stats.json,
filter_config.json, and the trained tokenizer models themselves --
CHOSEN_VOCAB_SIZE below picks which swept size to report on, not any
separate packaged/finalized tokenizer artifact; there isn't one).

Replaces the earlier generate_report.py template-generator approach: a
templated LaTeX writeup couldn't capture this project's actual methodology
depth as more than a fill-in-the-blanks document. Instead, this script
produces the real figures/tables, and the report's prose is written by
hand around them and around pipelines/phase1.sh's run logs
(pipelines/logs/), which record what a real end-to-end pipeline run
actually did.

Reuses, not reimplements:
  - scripts.processing.stats.corpus_stats.build_language_report() -- the
    same independently-verified filter-funnel/PASS-FAIL data corpus_stats.py's
    own CLI reports.
  - scripts.processing.tokenizer.train.measure_existing_sweep() -- re-measures
    fertility/UNK-rate live against whatever trained sweep models are on
    disk, rather than depending on any separately-written report file.

Usage:
    uv run scripts/processing/phase1_figs.py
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
import numpy as np
import seaborn as sns

from scripts.common.paths import get_repo_root
from scripts.processing.stats.corpus_stats import MANUAL_FRACTION_FLOOR, WORD_TARGET, build_language_report
from scripts.processing.tokenizer.train import FertilityStats, measure_existing_sweep

LANGS = ["hindi", "nepali"]
PALETTE = {"hindi": "#c0392b", "nepali": "#2471a3"}

# Chosen vocab size for both languages, and the model-size assumption it's
# weighed against -- a deliberate constant, not read from any packaged
# "final" tokenizer artifact (there isn't one; all six swept sizes are
# committed directly under <lang>/tokenizer/models/, and this is simply
# which one this project is using, changeable by editing this constant and
# re-running -- no separate finalize/repackage step required). See
# render_vocab_selection_notes() for the reasoning.
CHOSEN_VOCAB_SIZE = 16_384
COMPARISON_VOCAB_SIZE = 32_768
TARGET_MODEL_PARAMS = 25_000_000
ASSUMED_HIDDEN_DIM = 512

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.titlesize"] = 12


def load_all(repo_root: Path) -> dict:
    """
    Purpose: Load/derive every real artifact these figures need, once, for both languages.
    Parameters:
        repo_root: Repository root path.
    Return: {lang: {"corpus_report": ..., "filter_config": ..., "sweep_results": [...]}}
    """
    data = {}
    for lang in LANGS:
        filt_config_path = repo_root / lang / "perplexity_filter" / "models" / "final" / "filter_config.json"
        data[lang] = {
            "corpus_report": build_language_report(lang, repo_root),
            "filter_config": json.load(open(filt_config_path)) if filt_config_path.exists() else None,
            "sweep_results": measure_existing_sweep(repo_root, lang),
        }
    return data


def chosen_stats(results: list[FertilityStats]) -> FertilityStats | None:
    """
    Purpose: Look up CHOSEN_VOCAB_SIZE's measured stats within one
        language's already-computed sweep results.
    Parameters:
        results: sweep_results for one language, from measure_existing_sweep().
    Return: The matching FertilityStats, or None if that size wasn't swept/trained.
    """
    return next((s for s in results if s.vocab_size == CHOSEN_VOCAB_SIZE), None)


def fig_word_target_and_manual_fraction(data: dict, out_dir: Path) -> None:
    """Bar charts: kept words vs. 500M target, and manual fraction vs. 20% floor, per language."""
    langs_with_data = [lang for lang in LANGS if data[lang]["corpus_report"]]
    if not langs_with_data:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    bar_colors = [PALETTE[lang] for lang in langs_with_data]

    kept_words = [data[lang]["corpus_report"]["recounted_total_words"] / 1e6 for lang in langs_with_data]
    axes[0].bar([lang.capitalize() for lang in langs_with_data], kept_words, color=bar_colors, edgecolor="white")
    axes[0].axhline(WORD_TARGET / 1e6, color="black", linestyle="--", linewidth=1.3, label=f"{WORD_TARGET / 1e6:.0f}M target")
    axes[0].set_ylabel("Million words kept")
    axes[0].set_title("Total kept words vs. target")
    axes[0].legend()

    manual_pct = [data[lang]["corpus_report"]["manual_fraction"] * 100 for lang in langs_with_data]
    axes[1].bar([lang.capitalize() for lang in langs_with_data], manual_pct, color=bar_colors, edgecolor="white")
    axes[1].axhline(MANUAL_FRACTION_FLOOR * 100, color="black", linestyle="--", linewidth=1.3, label=f"{MANUAL_FRACTION_FLOOR:.0%} floor")
    axes[1].set_ylabel("Manual fraction (%)")
    axes[1].set_title("Manual-collection share vs. floor")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_dir / "word_target_and_manual_fraction.png")
    plt.close(fig)


def fig_filter_funnel(data: dict, out_dir: Path) -> None:
    """Grouped bar chart: seen -> clean-rejected -> perplexity-rejected -> dedup-rejected -> kept, per language x provenance."""
    langs_with_data = [lang for lang in LANGS if data[lang]["corpus_report"]]
    if not langs_with_data:
        return
    stages = ["seen", "clean_rejected", "perplexity_rejected", "dedup_rejected", "kept"]
    stage_labels = ["Seen", "Clean-rej.", "Perplexity-rej.", "Dedup-rej.", "Kept"]

    fig, axes = plt.subplots(1, len(langs_with_data), figsize=(7 * len(langs_with_data), 5.5))
    if len(langs_with_data) == 1:
        axes = [axes]
    for ax, lang in zip(axes, langs_with_data):
        by_prov = data[lang]["corpus_report"]["pipeline_stats"]["by_provenance"]
        x = np.arange(len(stages))
        width = 0.35
        for i, prov in enumerate(("downloaded", "manual")):
            c = by_prov.get(prov, {})
            values = [c.get(s, 0) / 1e6 for s in stages]
            ax.bar(x + (i - 0.5) * width, values, width, label=prov, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(stage_labels, rotation=20, ha="right")
        ax.set_ylabel("Million records")
        ax.set_title(f"{lang.capitalize()}: filter funnel")
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "filter_funnel.png")
    plt.close(fig)


def fig_dedup_outcomes(data: dict, out_dir: Path) -> None:
    """
    Horizontal bar chart (log-x) per language: dedup outcomes. A pie chart
    handles this data badly -- duplicate rates are tiny (well under 2%) next
    to "kept", so wedge labels overlap; a log-scale bar keeps every category
    legible regardless of how skewed the proportions are.
    """
    langs_with_data = [lang for lang in LANGS if data[lang]["corpus_report"] and data[lang]["corpus_report"]["pipeline_stats"].get("dedup_stats")]
    if not langs_with_data:
        return
    fig, axes = plt.subplots(1, len(langs_with_data), figsize=(7 * len(langs_with_data), 4.5))
    if len(langs_with_data) == 1:
        axes = [axes]
    for ax, lang in zip(axes, langs_with_data):
        ds = data[lang]["corpus_report"]["pipeline_stats"]["dedup_stats"]
        items = sorted(ds.items(), key=lambda kv: kv[1])
        labels = [k for k, _ in items]
        values = [v for _, v in items]
        total = sum(values)
        bars = ax.barh(labels, values, color=PALETTE[lang], edgecolor="white")
        ax.set_xscale("log")
        ax.set_xlabel("Count (log scale)")
        ax.set_title(f"{lang.capitalize()}: dedup outcomes")
        for bar, v in zip(bars, values):
            ax.text(bar.get_width() * 1.15, bar.get_y() + bar.get_height() / 2, f"{v:,} ({v / total:.1%})", va="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "dedup_outcomes.png")
    plt.close(fig)


def fig_vocab_sweep(data: dict, out_dir: Path) -> None:
    """
    Line plots comparing every vocab size actually swept (not just the
    chosen one), both languages: fertility, UNK rate, byte-fallback rate,
    compression (chars/token), subword entropy, single-token retention rate
    (STRR), and entropy-based bits-per-byte.
    """
    fig, axes = plt.subplots(2, 4, figsize=(24, 10.5))
    axes = list(axes.flat)  # materialized, not a one-shot iterator -- this gets zipped against multiple times below
    metrics = [
        ("fertility", 1.0, "Fertility (tokens/word)", "Fertility vs. vocab size"),
        ("unk_rate", 100.0, "UNK rate (%)", "UNK rate vs. vocab size"),
        ("byte_fallback_rate", 100.0, "Byte-fallback rate (%)", "Byte-fallback rate vs. vocab size"),
        ("chars_per_token", 1.0, "Characters per token", "Token compression efficiency (CPT) vs. vocab size"),
        ("subword_entropy", 1.0, "Subword entropy (bits)", "Subword entropy vs. vocab size"),
        ("single_token_retention_rate", 100.0, "STRR (%)", "Single-token retention rate vs. vocab size"),
        ("bits_per_byte", 1.0, "Bits per byte", "Bits-per-byte (entropy-based) vs. vocab size"),
    ]
    for lang in LANGS:
        results: list[FertilityStats] = data[lang]["sweep_results"]
        if not results:
            continue
        vocab_sizes = [s.vocab_size for s in results]
        for ax, (attr, scale, _, _) in zip(axes, metrics):
            ax.plot(vocab_sizes, [getattr(s, attr) * scale for s in results], marker="o", color=PALETTE[lang], label=lang.capitalize())

    for ax, (_, _, ylabel, title) in zip(axes, metrics):
        ax.axvline(CHOSEN_VOCAB_SIZE, color="black", linestyle="--", linewidth=1.2, label=f"chosen ({CHOSEN_VOCAB_SIZE:,})")
        ax.set_xscale("log")
        ax.set_xlabel("Vocab size")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
    axes[-1].axis("off")  # 7 metrics in an 8-slot grid -- hide the unused last cell

    fig.tight_layout()
    fig.savefig(out_dir / "vocab_sweep.png")
    plt.close(fig)


def render_vocab_selection_notes(data: dict) -> str:
    """
    Purpose: Explain why CHOSEN_VOCAB_SIZE was picked over the larger
        COMPARISON_VOCAB_SIZE -- weighing measured fertility against
        embedding-parameter cost for TARGET_MODEL_PARAMS. Numbers are
        looked up from the same sweep_results the tables above render,
        not re-derived or hand-typed.
    Parameters:
        data: load_all()'s output.
    Return: Markdown source for this note.
    """
    chosen_embed = CHOSEN_VOCAB_SIZE * ASSUMED_HIDDEN_DIM
    comparison_embed = COMPARISON_VOCAB_SIZE * ASSUMED_HIDDEN_DIM
    chosen_frac = chosen_embed / TARGET_MODEL_PARAMS
    comparison_frac = comparison_embed / TARGET_MODEL_PARAMS

    lines = ["## Vocabulary Size Selection", ""]
    lines.append(
        f"This project targets a {TARGET_MODEL_PARAMS / 1e6:.0f}M-parameter model per language "
        f"(Phase 2 architecture not yet finalized; hidden_dim assumed at {ASSUMED_HIDDEN_DIM}, tied "
        "input/output embeddings). At that scale the embedding table (|V| x hidden_dim) is a "
        "direct, non-trivial slice of the total parameter budget. Fertility improves monotonically "
        "across the entire swept range with no knee reached (see the vocab sweep table above per "
        "language), so fertility alone always favors the largest tested size and can't be the sole "
        "criterion here."
    )
    lines.append("")
    lines.append(f"| Language | Fertility @ {CHOSEN_VOCAB_SIZE:,} | Fertility @ {COMPARISON_VOCAB_SIZE:,} | Relative gain |")
    lines.append("|---|---:|---:|---:|")
    for lang in LANGS:
        results = data[lang]["sweep_results"]
        chosen = chosen_stats(results)
        comparison = next((s for s in results if s.vocab_size == COMPARISON_VOCAB_SIZE), None)
        if not chosen or not comparison:
            continue
        rel_gain = (chosen.fertility - comparison.fertility) / chosen.fertility
        lines.append(f"| {lang.capitalize()} | {chosen.fertility:.3f} | {comparison.fertility:.3f} | {rel_gain:.1%} |")
    lines.append("")
    lines.append(f"Embedding-parameter cost at hidden_dim={ASSUMED_HIDDEN_DIM}:")
    lines.append(f"- |V|={CHOSEN_VOCAB_SIZE:,}: {chosen_embed / 1e6:.2f}M params ({chosen_frac:.1%} of the {TARGET_MODEL_PARAMS / 1e6:.0f}M budget).")
    lines.append(f"- |V|={COMPARISON_VOCAB_SIZE:,}: {comparison_embed / 1e6:.2f}M params ({comparison_frac:.1%} of the {TARGET_MODEL_PARAMS / 1e6:.0f}M budget).")
    lines.append("")
    lines.append(
        f"Moving from {CHOSEN_VOCAB_SIZE:,} to {COMPARISON_VOCAB_SIZE:,} buys only a modest fertility "
        f"improvement at the cost of {(comparison_embed - chosen_embed) / 1e6:.2f}M additional embedding "
        f"params (~{(comparison_frac - chosen_frac):.1%} of the entire budget) that would otherwise go to "
        "transformer backbone capacity. **Chosen vocabulary size: "
        f"{CHOSEN_VOCAB_SIZE:,} for both languages.** If Phase 2's real architecture adopts a materially "
        "different hidden_dim, recompute this tradeoff (edit CHOSEN_VOCAB_SIZE/ASSUMED_HIDDEN_DIM in "
        "phase1_figs.py and re-run -- no retraining needed, every swept size is already trained)."
    )
    return "\n".join(lines)


def render_tables_markdown(data: dict) -> str:
    """
    Purpose: Render every tabular result (filter funnel, rejection reasons,
        dedup stats, independently re-counted splits, vocab sweep, and a
        top-line summary) as a single Markdown reference document -- source
        material for hand-writing the actual report, not the report itself.
    Parameters:
        data: load_all()'s output.
    Return: Full Markdown document as a string.
    """
    lines = ["# Phase 1 Tables", "", "Generated by `scripts/processing/phase1_figs.py` from live data -- reference material for writing report/phase1/report.tex, not itself the report.", ""]

    lines.append("## Summary")
    lines.append("")
    lines.append(
        "| Language | Kept words | Word target | Manual % | Manual floor | Chosen vocab | Fertility | "
        "CPT | Entropy (bits) | STRR | Bits/byte | Perplexity threshold |"
    )
    lines.append("|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for lang in LANGS:
        cr = data[lang]["corpus_report"]
        cs = chosen_stats(data[lang]["sweep_results"])
        filt = data[lang]["filter_config"]
        if not cr:
            lines.append(f"| {lang.capitalize()} | pipeline not yet run | | | | | | | | | | |")
            continue
        word_status = "PASS" if cr["meets_word_target"] else "SHORT"
        manual_status = "PASS" if cr["meets_manual_floor"] else "BELOW"
        chosen_vocab_str = f"{CHOSEN_VOCAB_SIZE:,}" if cs else "n/a"
        fertility_str = f"{cs.fertility:.3f}" if cs else "n/a"
        cpt_str = f"{cs.chars_per_token:.2f}" if cs else "n/a"
        entropy_str = f"{cs.subword_entropy:.2f}" if cs else "n/a"
        strr_str = f"{cs.single_token_retention_rate:.1%}" if cs else "n/a"
        bpb_str = f"{cs.bits_per_byte:.3f}" if cs else "n/a"
        threshold_str = f"{filt['reject_threshold_perplexity']:.1f}" if filt else "n/a"
        lines.append(
            f"| {lang.capitalize()} | {cr['recounted_total_words']:,} | {word_status} of {WORD_TARGET:,} | "
            f"{cr['manual_fraction']:.1%} | {manual_status} {MANUAL_FRACTION_FLOOR:.0%} floor | "
            f"{chosen_vocab_str} | {fertility_str} | {cpt_str} | {entropy_str} | {strr_str} | {bpb_str} | {threshold_str} |"
        )
    lines.append("")
    lines.append(render_vocab_selection_notes(data))
    lines.append("")

    for lang in LANGS:
        cr = data[lang]["corpus_report"]
        if not cr:
            continue
        stats = cr["pipeline_stats"]
        lines.append(f"## {lang.capitalize()}")
        lines.append("")

        lines.append("### Filter funnel by provenance")
        lines.append("")
        lines.append("| Provenance | Seen | Words seen | Clean-rejected | Perplexity-rejected | Dedup-rejected | Kept | Words kept |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for prov in ("downloaded", "manual"):
            c = stats["by_provenance"].get(prov, {})
            lines.append(
                f"| {prov} | {c.get('seen', 0):,} | {c.get('words_seen', 0):,} | "
                f"{c.get('clean_rejected', 0):,} | {c.get('perplexity_rejected', 0):,} | "
                f"{c.get('dedup_rejected', 0):,} | {c.get('kept', 0):,} | {c.get('words_kept', 0):,} |"
            )
        lines.append("")

        rejections = stats.get("rejection_reasons", {})
        if rejections:
            lines.append("### Clean-stage rejection reasons")
            lines.append("")
            lines.append("| Reason | Count |")
            lines.append("|---|---:|")
            for reason, count in sorted(rejections.items(), key=lambda kv: -kv[1]):
                lines.append(f"| {reason} | {count:,} |")
            lines.append("")

        dedup_stats = stats.get("dedup_stats", {})
        if dedup_stats:
            lines.append("### Dedup stats")
            lines.append("")
            lines.append("| Outcome | Count |")
            lines.append("|---|---:|")
            for k, v in dedup_stats.items():
                lines.append(f"| {k} | {v:,} |")
            lines.append("")

        lines.append("### Splits (independently re-counted from processed files)")
        lines.append("")
        lines.append("| Split | Rows | Words |")
        lines.append("|---|---:|---:|")
        for split, s in cr["recount"].items():
            lines.append(f"| {split} | {s['rows']:,} | {s['words']:,} |")
        lines.append("")

        results = data[lang]["sweep_results"]
        if results:
            lines.append("### Vocab sweep (measured live against already-trained models, every swept size compared)")
            lines.append("")
            lines.append(
                "| Vocab size | Held-out words | Held-out tokens | Fertility (tokens/word) | UNK rate | "
                "Byte-fallback rate | Chars/token | Bytes/token | Subword entropy (bits) | STRR | Bits/byte |"
            )
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for s in results:
                lines.append(
                    f"| {s.vocab_size:,} | {s.words:,} | {s.tokens:,} | {s.fertility:.3f} | "
                    f"{s.unk_rate:.4%} | {s.byte_fallback_rate:.4%} | {s.chars_per_token:.2f} | "
                    f"{s.compression_bytes_per_token:.2f} | {s.subword_entropy:.2f} | {s.single_token_retention_rate:.1%} | "
                    f"{s.bits_per_byte:.3f} |"
                )
            lines.append("")

    return "\n".join(lines)


def main() -> None:
    """
    Purpose: CLI entry point -- generates every figure and the tables
        document into report/phase1/figures/.
    Parameters: None.
    Return: None.
    """
    repo_root = get_repo_root()
    out_dir = repo_root / "report" / "phase1" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    data = load_all(repo_root)

    print("Generating figures...")
    fig_word_target_and_manual_fraction(data, out_dir)
    fig_filter_funnel(data, out_dir)
    fig_dedup_outcomes(data, out_dir)
    fig_vocab_sweep(data, out_dir)

    print("Rendering tables...")
    tables_path = out_dir / "tables.md"
    tables_path.write_text(render_tables_markdown(data), encoding="utf-8")

    written = sorted(p.name for p in out_dir.iterdir() if p.is_file())
    print(f"\nWrote {len(written)} file(s) to {out_dir}:")
    for name in written:
        print(f"  {name}")


if __name__ == "__main__":
    main()
