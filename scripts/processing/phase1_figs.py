"""
phase1_figs.py (scripts.processing)

Purpose: Generate the complete suite of publication-quality plots, tables,
and statistical visualizations that inform the Phase 1 report -- written to
report/phase1/figures/ -- directly from this project's real output artifacts
(pipeline_stats.json, filter_config.json, and the trained tokenizer models).

Generated Figures:
  1. word_target_and_manual_fraction.png - Kept words vs. 500M target & manual % vs. 20% floor
  2. token_distribution_provenance.png   - Actual token yield (manual vs. downloaded) vs. 500M target
  3. filter_funnel.png                   - Stage-by-stage rejection funnel by provenance
  4. dedup_outcomes.png                  - Exact, near, and cross-provenance duplicate breakdown
  5. vocab_sweep.png                     - 7-metric grid across swept vocab sizes (4k-65k)
  6. zipf_distributions.png              - Rank-frequency (Zipf) and token-length distributions
  7. vocab_composition.png               - Vocabulary slot breakdown (merges, single-chars, byte-fallback)
  8. akshara_preservation.png            - Linguistic syllable (akshara) preservation breakdown
  9. difficulty_fertility_curves.png     - Fertility progression across 6 linguistic difficulty tiers
  10. tokenizer_throughput.png           - Single-thread vs. 8-thread encoding throughput benchmarks
  11. vocab_cost_benefit.png             - Embedding param cost vs. bits-per-byte crossover, the core vocab-size tradeoff
  12. tables.md                          - Reference markdown tables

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
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sentencepiece as spm

from scripts.common.paths import get_repo_root
from scripts.processing.cleaning.quality_filters import clean_record
from scripts.processing.common.records import iter_downloaded, iter_manual
from scripts.processing.stats.corpus_stats import MANUAL_FRACTION_FLOOR, WORD_TARGET, build_language_report
from scripts.processing.tokenizer.train import (
    VOCAB_SWEEP,
    FertilityStats,
    load_held_out_texts,
    measure_existing_sweep,
    normalize_for_tokenizer,
)

LANGS = ["hindi", "nepali"]
PALETTE = {"hindi": "#c0392b", "nepali": "#2471a3"}

CHOSEN_VOCAB_SIZE = 8_192
COMPARISON_VOCAB_SIZE = 16_384
TARGET_MODEL_PARAMS = 25_000_000
ASSUMED_HIDDEN_DIM = 512
PROVENANCE_SAMPLE_CAP = 8_000

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.titlesize"] = 12

CONSONANTS = set(chr(c) for c in range(0x0915, 0x093A)) | set(chr(c) for c in range(0x0958, 0x0960))
INDEP_VOWELS = set(chr(c) for c in range(0x0904, 0x0915)) | set(chr(c) for c in range(0x0960, 0x0964))
MATRAS = set(chr(c) for c in range(0x093E, 0x094D))
VIRAMA = "\u094D"
NUKTA = "\u093C"
TRAILING_MODIFIERS = set("\u0901\u0902\u0903\u093D")


def akshara_spans(word: str):
    """Linguistic syllable/akshara segmenter for Devanagari."""
    spans = []
    i = 0
    n = len(word)
    while i < n:
        start = i
        c = word[i]
        if c in INDEP_VOWELS:
            i += 1
            if i < n and word[i] == NUKTA:
                i += 1
            while i < n and word[i] in TRAILING_MODIFIERS:
                i += 1
            spans.append((start, i, word[start:i]))
            continue
        if c in CONSONANTS:
            i += 1
            if i < n and word[i] == NUKTA:
                i += 1
            while i + 1 < n and word[i] == VIRAMA and word[i + 1] in CONSONANTS:
                i += 2
                if i < n and word[i] == NUKTA:
                    i += 1
            if i < n and word[i] in MATRAS:
                i += 1
            while i < n and word[i] in TRAILING_MODIFIERS:
                i += 1
            spans.append((start, i, word[start:i]))
            continue
        i += 1
        spans.append((start, i, word[start:i]))
    return spans


def classify_word_tokenization(word: str, sp: spm.SentencePieceProcessor):
    spans = akshara_spans(word)
    if not spans:
        return "no_akshara"
    pieces = sp.encode(word, out_type=str)
    if any(p.startswith("<0x") for p in pieces):
        return "byte_fallback"
    offsets = []
    pos = 0
    for p in pieces:
        clean_p = p.lstrip(chr(0x2581))
        offsets.append((pos, pos + len(clean_p)))
        pos += len(clean_p)

    akshara_boundaries = {s[0] for s in spans} | {s[1] for s in spans}
    token_boundaries = {o[0] for o in offsets} | {o[1] for o in offsets}

    if token_boundaries.issubset(akshara_boundaries):
        return "intact"

    internal_split = False
    matra_split = False
    for a_start, a_end, a_text in spans:
        internal_cuts = [b for b in token_boundaries if a_start < b < a_end]
        if internal_cuts:
            internal_split = True
            for cut in internal_cuts:
                cut_char = word[cut] if cut < len(word) else ""
                if cut_char in MATRAS:
                    matra_split = True
    if matra_split:
        return "matra_split"
    if internal_split:
        return "other_intra_akshara_split"
    return "intact"


def load_all(repo_root: Path) -> dict:
    """Load and derive every real artifact for both languages."""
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
    return next((s for s in results if s.vocab_size == CHOSEN_VOCAB_SIZE), None)


def fig_word_target_and_manual_fraction(data: dict, out_dir: Path) -> None:
    """Bar charts: kept words vs. 500M target, and manual fraction vs. 20% floor."""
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
    """Grouped bar chart: seen -> clean-rejected -> perplexity-rejected -> dedup-rejected -> kept."""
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
    """Horizontal bar chart (log-x) per language: dedup outcomes."""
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
    """Line plots comparing swept vocab sizes across 7 core metrics."""
    fig, axes = plt.subplots(2, 4, figsize=(24, 10.5))
    axes = list(axes.flat)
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
    axes[-1].axis("off")

    fig.tight_layout()
    fig.savefig(out_dir / "vocab_sweep.png")
    plt.close(fig)


def fig_vocab_cost_benefit(data: dict, out_dir: Path) -> None:
    """
    Cost-vs-benefit crossover plot for vocab size selection: embedding
    parameter share of the fixed TARGET_MODEL_PARAMS budget (the cost, which
    grows linearly with |V|) against bits-per-byte (the benefit, which
    improves with diminishing returns) on the same |V| axis, one panel per
    language. Bits-per-byte, not raw fertility or per-token perplexity, is
    used for "benefit" because it is the one metric in the sweep that is
    directly comparable across different vocab sizes -- entropy per token
    isn't, since a bigger vocab trivially lowers loss-per-token just by
    packing more original text into each token.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, lang in zip(axes, LANGS):
        results: list[FertilityStats] = data[lang]["sweep_results"]
        if not results:
            continue
        results = sorted(results, key=lambda s: s.vocab_size)
        vocab_sizes = [s.vocab_size for s in results]
        embed_pct = [(v * ASSUMED_HIDDEN_DIM) / TARGET_MODEL_PARAMS * 100 for v in vocab_sizes]
        bpb = [s.bits_per_byte for s in results]

        ax.set_xscale("log")
        l1, = ax.plot(vocab_sizes, embed_pct, marker="s", color="#c0392b", label="Embedding cost (% of 25M param budget)")
        ax.set_xlabel("Vocab size (|V|, log scale)")
        ax.set_ylabel("Embedding cost (% of param budget)", color="#c0392b")
        ax.tick_params(axis="y", labelcolor="#c0392b")

        ax2 = ax.twinx()
        l2, = ax2.plot(vocab_sizes, bpb, marker="o", color="#2471a3", label="Bits per byte (lower = better)")
        ax2.set_ylabel("Bits per byte", color="#2471a3")
        ax2.tick_params(axis="y", labelcolor="#2471a3")

        vline = ax.axvline(CHOSEN_VOCAB_SIZE, color="black", linestyle="--", linewidth=1.2)
        ax.axvline(COMPARISON_VOCAB_SIZE, color="gray", linestyle=":", linewidth=1.0)
        ax.set_title(f"{lang.capitalize()}: embedding cost vs. compression benefit")
        ax.legend([l1, l2, vline], ["Embedding cost", "Bits per byte", f"chosen ({CHOSEN_VOCAB_SIZE:,})"], fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "vocab_cost_benefit.png")
    plt.close(fig)


def compute_provenance_token_estimates(repo_root: Path, data: dict) -> dict:
    """
    Purpose: Real, live estimate of total tokens per language, split by
        manual vs. downloaded provenance -- NOT a hardcoded number. For
        each (language, provenance) pair, samples up to
        PROVENANCE_SAMPLE_CAP cleaned documents, encodes them with the
        CHOSEN_VOCAB_SIZE tokenizer, measures the real sample fertility
        (tokens/word), then multiplies that fertility by the provenance's
        actual kept-word count from pipeline_stats.json. This is the same
        methodology notebooks/04_vocab_distribution.ipynb used, kept here
        so this script no longer depends on that notebook (or a stale
        hardcoded number) ever being re-run to stay accurate -- changing
        CHOSEN_VOCAB_SIZE and re-running this script is now enough on its own.
    Parameters:
        repo_root: Repository root path.
        data: load_all()'s output (used for each language's real kept-word counts by provenance).
    Return: {lang: {"manual": {...}, "downloaded": {...}, "total_tokens": float}}.
    """
    results = {}
    for lang in LANGS:
        model_path = repo_root / lang / "tokenizer" / "models" / f"{lang}_bpe_{CHOSEN_VOCAB_SIZE}.model"
        sp = spm.SentencePieceProcessor(model_file=str(model_path))
        by_prov = data[lang]["corpus_report"]["pipeline_stats"]["by_provenance"]

        lang_result = {}
        for prov, iterator in (("manual", iter_manual(lang, repo_root)), ("downloaded", iter_downloaded(lang, repo_root))):
            words = tokens = n = 0
            for record in iterator:
                cleaned, reason = clean_record(record)
                if cleaned is None:
                    continue
                text = normalize_for_tokenizer(cleaned.text)
                words += len(text.split())
                tokens += len(sp.encode(text, out_type=int))
                n += 1
                if n >= PROVENANCE_SAMPLE_CAP:
                    break
            sample_fertility = tokens / words if words else 0.0
            real_words_kept = by_prov.get(prov, {}).get("words_kept", 0)
            lang_result[prov] = {
                "sample_docs": n,
                "sample_fertility": sample_fertility,
                "real_words_kept": real_words_kept,
                "est_tokens": real_words_kept * sample_fertility,
            }
        lang_result["total_tokens"] = lang_result["manual"]["est_tokens"] + lang_result["downloaded"]["est_tokens"]
        results[lang] = lang_result
        print(
            f"  [{lang}] manual: fertility={lang_result['manual']['sample_fertility']:.4f} -> "
            f"{lang_result['manual']['est_tokens']:,.0f} tokens | downloaded: "
            f"fertility={lang_result['downloaded']['sample_fertility']:.4f} -> "
            f"{lang_result['downloaded']['est_tokens']:,.0f} tokens | total={lang_result['total_tokens']:,.0f}"
        )
    return results


def fig_token_distribution_provenance(token_estimates: dict, out_dir: Path) -> None:
    """Token contribution by provenance (4 + 2 numbers) and total vs 500M target."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(LANGS))
    width = 0.35
    manual_tokens = [token_estimates[lang]["manual"]["est_tokens"] / 1e6 for lang in LANGS]
    downloaded_tokens = [token_estimates[lang]["downloaded"]["est_tokens"] / 1e6 for lang in LANGS]
    total_tokens = [token_estimates[lang]["total_tokens"] / 1e6 for lang in LANGS]

    b1 = axes[0].bar(x - width / 2, manual_tokens, width, label="Manual sources", color="#27ae60", edgecolor="white")
    b2 = axes[0].bar(x + width / 2, downloaded_tokens, width, label="Downloaded (Sangraha)", color="#2980b9", edgecolor="white")
    for bar in list(b1) + list(b2):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 8, f"{bar.get_height():.1f}M", ha="center", fontsize=9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([l.capitalize() for l in LANGS])
    axes[0].set_ylabel("Estimated million tokens")
    axes[0].set_title(f"Token contribution by provenance (|V|={CHOSEN_VOCAB_SIZE:,})")
    axes[0].legend()

    bars = axes[1].bar([l.capitalize() for l in LANGS], total_tokens, color=[PALETTE[l] for l in LANGS], edgecolor="white", width=0.5)
    for bar in bars:
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10, f"{bar.get_height():.1f}M", ha="center", fontsize=10, fontweight="bold")
    axes[1].axhline(500, color="black", linestyle="--", linewidth=1.3, label="500M token target")
    axes[1].set_ylabel("Estimated million tokens")
    axes[1].set_title("Total corpus token volume vs. 500M target")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "token_distribution_provenance.png")
    plt.close(fig)


def fig_zipf_and_length_distributions(models: dict, held_out: dict, out_dir: Path) -> None:
    """Zipf rank-frequency curve and token length distribution."""
    zipf_data = {}
    token_len_data = {}
    for lang in LANGS:
        sp = models[(lang, CHOSEN_VOCAB_SIZE)]
        sample = held_out[lang]
        piece_counts = Counter()
        lengths = []
        for text in sample:
            pieces = sp.encode(text, out_type=str)
            piece_counts.update(pieces)
            lengths.extend(len(p.lstrip(chr(0x2581))) for p in pieces)
        zipf_data[lang] = piece_counts
        token_len_data[lang] = lengths

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for lang, counts in zipf_data.items():
        freqs = sorted(counts.values(), reverse=True)
        ranks = np.arange(1, len(freqs) + 1)
        axes[0].loglog(ranks, freqs, label=f"{lang.capitalize()} (used: {len(freqs):,}/{CHOSEN_VOCAB_SIZE:,})",
                      color=PALETTE[lang], linewidth=1.8)
    axes[0].set_xlabel("Token rank (log)")
    axes[0].set_ylabel("Token frequency (log)")
    axes[0].set_title("Token rank-frequency (Zipf) on held-out text")
    axes[0].legend()

    len_df = pd.DataFrame([{"language": l.capitalize(), "length": ln} for l, lens in token_len_data.items() for ln in lens if ln <= 15])
    sns.histplot(data=len_df, x="length", hue="language", stat="density", common_norm=False,
                 discrete=True, multiple="dodge", shrink=0.85, palette={"Hindi": PALETTE["hindi"], "Nepali": PALETTE["nepali"]}, ax=axes[1])
    axes[1].set_xlabel("Token length (characters)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Usage-weighted token length distribution")
    fig.tight_layout()
    fig.savefig(out_dir / "zipf_distributions.png")
    plt.close(fig)


def fig_vocab_composition(models: dict, out_dir: Path) -> None:
    """Vocabulary piece categories breakdown."""
    composition_rows = []
    for lang in LANGS:
        sp = models[(lang, CHOSEN_VOCAB_SIZE)]
        n = sp.vocab_size()
        byte_fallback = other_special = single_char = multi_char = 0
        for i in range(n):
            piece = sp.id_to_piece(i)
            if piece.startswith("<0x") and piece.endswith(">"):
                byte_fallback += 1
            elif piece in ("<unk>", "<s>", "</s>", "<pad>"):
                other_special += 1
            else:
                stripped = piece.lstrip(chr(0x2581))
                if len(stripped) <= 1:
                    single_char += 1
                else:
                    multi_char += 1
        composition_rows.append({"language": lang.capitalize(), "category": "Byte-fallback (fixed 256)", "count": byte_fallback})
        composition_rows.append({"language": lang.capitalize(), "category": "Special (<unk>/<s>/</s>)", "count": other_special})
        composition_rows.append({"language": lang.capitalize(), "category": "Single-character base", "count": single_char})
        composition_rows.append({"language": lang.capitalize(), "category": "Multi-char BPE subword merges", "count": multi_char})

    comp_df = pd.DataFrame(composition_rows)
    pivot = comp_df.pivot(index="language", columns="category", values="count")
    pivot = pivot[["Byte-fallback (fixed 256)", "Special (<unk>/<s>/</s>)", "Single-character base", "Multi-char BPE subword merges"]]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    pivot_pct = pivot.div(pivot.sum(axis=1), axis=0) * 100
    pivot_pct.plot(kind="barh", stacked=True, ax=ax, colormap="tab20c", edgecolor="white", linewidth=0.8)
    ax.set_xlabel("Vocabulary Share (%)")
    ax.set_title(f"Vocabulary composition breakdown (|V|={CHOSEN_VOCAB_SIZE:,})")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "vocab_composition.png")
    plt.close(fig)


def fig_akshara_preservation(models: dict, held_out: dict, out_dir: Path) -> None:
    """Linguistic syllable (Akshara) preservation breakdown."""
    akshara_rows = []
    for lang in LANGS:
        sp = models[(lang, CHOSEN_VOCAB_SIZE)]
        seen = set()
        for text in held_out[lang][:4000]:
            for word in text.split():
                if word in seen:
                    continue
                seen.add(word)
                cat = classify_word_tokenization(word, sp)
                akshara_rows.append({"language": lang, "category": cat})

    ak_df = pd.DataFrame(akshara_rows)
    ak_summary = ak_df.groupby(["language", "category"]).size().reset_index(name="count")
    ak_summary["pct"] = ak_summary.groupby("language")["count"].transform(lambda x: x / x.sum())

    pivot_ak = ak_summary.pivot(index="language", columns="category", values="pct") * 100
    cols = [c for c in ["intact", "matra_split", "other_intra_akshara_split", "byte_fallback"] if c in pivot_ak.columns]
    pivot_ak = pivot_ak[cols]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    pivot_ak.plot(kind="bar", stacked=True, ax=ax, colormap="coolwarm_r", edgecolor="white", linewidth=0.8)
    ax.set_ylabel("% of distinct sampled words")
    ax.set_xlabel("Language")
    ax.set_title("Linguistic syllable (Akshara) preservation breakdown")
    ax.set_xticklabels([l.capitalize() for l in pivot_ak.index], rotation=0)
    ax.legend(title="Segmentation type", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "akshara_preservation.png")
    plt.close(fig)


def fig_difficulty_fertility_curves(models: dict, out_dir: Path) -> None:
    """Sentence difficulty fertility curves from Trivial to Extreme."""
    STRESS_SENTENCES = [
        ("1. Trivial", "hindi", "यह एक अच्छा दिन है।"),
        ("1. Trivial", "nepali", "यो एउटा राम्रो दिन हो।"),
        ("2. Simple", "hindi", "प्रधानमंत्री ने नई योजना की घोषणा की।"),
        ("2. Simple", "nepali", "प्रधानमन्त्रीले नयाँ योजनाको घोषणा गरे।"),
        ("3. Moderate", "hindi", "सर्वोच्च न्यायालय ने ऐतिहासिक फैसला सुनाते हुए नागरिकों के अधिकारों की रक्षा की।"),
        ("3. Moderate", "nepali", "सर्वोच्च अदालतले ऐतिहासिक फैसला सुनाउँदै नागरिक अधिकारको रक्षा गर्‍यो।"),
        ("4. Complex", "hindi", "जलवायु परिवर्तन के दुष्परिणामों से निपटने के लिए अंतरराष्ट्रीय स्तर पर कड़े कदम उठाए जा रहे हैं।"),
        ("4. Complex", "nepali", "जलवायु परिवर्तनका दुष्परिणामसँग जुध्न अन्तर्राष्ट्रिय स्तरमा कडा कदम चालिँदैछ।"),
        ("5. Technical", "hindi", "क्वांटम कंप्यूटिंग और क्रिप्टोग्राफी के समन्वय से साइबर सुरक्षा के नए आयाम स्थापित हो रहे हैं।"),
        ("5. Technical", "nepali", "क्वान्टम कम्प्युटिङ र क्रिप्टोग्राफीको समन्वयले साइबर सुरक्षाका नयाँ आयाम स्थापित गर्दैछन्।"),
        ("6. Extreme", "hindi", "न्यूरालिंक के ब्रेन-चिप इम्प्लांट ने पक्षाघातग्रस्त रोगियों में न्यूरोप्लास्टिसिटी की पुष्टि की।"),
        ("6. Extreme", "nepali", "न्युरालिंकको ब्रेन-चिप इम्प्लान्टले पक्षाघात भएका बिरामीहरूमा न्युरोप्लास्टिसिटी पुष्टि गर्‍यो।"),
    ]

    s_rows = []
    for difficulty, lang, sentence in STRESS_SENTENCES:
        words = len(sentence.split())
        for vocab_size in VOCAB_SWEEP:
            sp = models.get((lang, vocab_size))
            if sp:
                toks = len(sp.encode(sentence, out_type=str))
                s_rows.append({"difficulty": difficulty, "language": lang, "vocab_size": vocab_size, "fertility": toks / words})

    s_df = pd.DataFrame(s_rows)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, lang in zip(axes, LANGS):
        sub = s_df[s_df.language == lang]
        for vocab_size in VOCAB_SWEEP:
            vsub = sub[sub.vocab_size == vocab_size].sort_values("difficulty")
            ax.plot([d.split(". ")[1] for d in vsub.difficulty], vsub.fertility, marker="o", label=f"|V|={vocab_size//1024}k")
        ax.set_xlabel("Linguistic difficulty level")
        ax.set_ylabel("Fertility (tokens/word)")
        ax.set_title(f"{lang.capitalize()}: fertility by linguistic difficulty x |V|")
        ax.tick_params(axis="x", rotation=20)
        ax.legend(title="Vocab size", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "difficulty_fertility_curves.png")
    plt.close(fig)


def fig_tokenizer_throughput(models: dict, held_out: dict, out_dir: Path) -> None:
    """Encoding speed comparison across single-thread and 8-threads."""
    throughput_rows = []
    for (lang, vocab_size), sp in models.items():
        sample = held_out[lang][:2000]
        total_bytes = sum(len(t.encode("utf-8")) for t in sample)

        t0 = time.perf_counter()
        single_encoded = [sp.encode(t, out_type=int) for t in sample]
        single_elapsed = time.perf_counter() - t0
        single_tokens = sum(len(e) for e in single_encoded)

        t0 = time.perf_counter()
        multi_encoded = sp.encode(sample, out_type=int, num_threads=8)
        multi_elapsed = time.perf_counter() - t0
        multi_tokens = sum(len(e) for e in multi_encoded)

        throughput_rows.append({
            "language": lang.capitalize(),
            "vocab_size": vocab_size,
            "single_thread_tokens_per_sec": single_tokens / single_elapsed if single_elapsed else 0,
            "multi_thread_tokens_per_sec": multi_tokens / multi_elapsed if multi_elapsed else 0,
            "single_thread_mb_per_sec": (total_bytes / 1e6) / single_elapsed if single_elapsed else 0,
            "multi_thread_mb_per_sec": (total_bytes / 1e6) / multi_elapsed if multi_elapsed else 0,
        })

    tp_df = pd.DataFrame(throughput_rows)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    plot_df = tp_df.melt(id_vars=["language", "vocab_size"],
                         value_vars=["single_thread_tokens_per_sec", "multi_thread_tokens_per_sec"],
                         var_name="mode", value_name="tokens_per_sec")
    plot_df["mode"] = plot_df["mode"].map({"single_thread_tokens_per_sec": "1 thread", "multi_thread_tokens_per_sec": "8 threads"})
    plot_df["label"] = plot_df.language + "\n" + (plot_df.vocab_size // 1024).astype(str) + "k"
    sns.barplot(data=plot_df, x="label", y="tokens_per_sec", hue="mode", ax=axes[0], palette="mako")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Tokens / second")
    axes[0].set_title("Encoding speed: 1 vs. 8 threads (tokens/sec)")
    axes[0].tick_params(axis="x", rotation=30)

    plot_df_mb = tp_df.melt(id_vars=["language", "vocab_size"],
                            value_vars=["single_thread_mb_per_sec", "multi_thread_mb_per_sec"],
                            var_name="mode", value_name="mb_per_sec")
    plot_df_mb["mode"] = plot_df_mb["mode"].map({"single_thread_mb_per_sec": "1 thread", "multi_thread_mb_per_sec": "8 threads"})
    plot_df_mb["label"] = plot_df_mb.language + "\n" + (plot_df_mb.vocab_size // 1024).astype(str) + "k"
    sns.barplot(data=plot_df_mb, x="label", y="mb_per_sec", hue="mode", ax=axes[1], palette="mako")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Throughput (MB / second)")
    axes[1].set_title("Encoding speed: 1 vs. 8 threads (MB/sec)")
    axes[1].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out_dir / "tokenizer_throughput.png")
    plt.close(fig)


def render_vocab_selection_notes(data: dict) -> str:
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


def render_token_estimate_markdown(token_estimates: dict) -> str:
    """Render the live per-provenance token estimate as its own markdown section."""
    lines = [
        "## Token Estimate by Provenance",
        "",
        f"Real, live-measured estimate (not hardcoded) at the chosen vocab size, |V|={CHOSEN_VOCAB_SIZE:,}. "
        f"Sample fertility is measured on up to {PROVENANCE_SAMPLE_CAP:,} cleaned documents per provenance, "
        "then multiplied by that provenance's actual kept-word count from pipeline_stats.json.",
        "",
        "| Language | Provenance | Sample Docs | Sample Fertility | Kept Words | Est. Tokens | Token Share |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for lang in LANGS:
        est = token_estimates[lang]
        total = est["total_tokens"]
        for prov in ("manual", "downloaded"):
            p = est[prov]
            share = p["est_tokens"] / total if total else 0.0
            lines.append(
                f"| {lang.capitalize()} | {prov} | {p['sample_docs']:,} | {p['sample_fertility']:.4f} | "
                f"{p['real_words_kept']:,} | {p['est_tokens']:,.0f} | {share:.1%} |"
            )
        lines.append(f"| **{lang.capitalize()}** | **TOTAL** | | | | **{total:,.0f}** | **100.0%** |")
    lines.append("")
    return "\n".join(lines)


def render_tables_markdown(data: dict, token_estimates: dict) -> str:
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
    lines.append(render_token_estimate_markdown(token_estimates))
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
    repo_root = get_repo_root()
    out_dir = repo_root / "report" / "phase1" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    data = load_all(repo_root)

    print("Loading models and held-out validation samples...")
    models = {}
    for lang in LANGS:
        for vocab_size in VOCAB_SWEEP:
            model_path = repo_root / lang / "tokenizer" / "models" / f"{lang}_bpe_{vocab_size}.model"
            if model_path.exists():
                models[(lang, vocab_size)] = spm.SentencePieceProcessor(model_file=str(model_path))

    held_out = {}
    for lang in LANGS:
        val_path = repo_root / lang / "data" / "processed" / "val" / "val.jsonl"
        held_out[lang] = load_held_out_texts(val_path, 8000)

    print(f"Computing live per-provenance token estimates at |V|={CHOSEN_VOCAB_SIZE:,} (this samples real records, takes a while)...")
    token_estimates = compute_provenance_token_estimates(repo_root, data)

    print("Generating core figures...")
    fig_word_target_and_manual_fraction(data, out_dir)
    fig_token_distribution_provenance(token_estimates, out_dir)
    fig_filter_funnel(data, out_dir)
    fig_dedup_outcomes(data, out_dir)
    fig_vocab_sweep(data, out_dir)
    fig_vocab_cost_benefit(data, out_dir)

    print("Generating statistical and linguistic figures...")
    fig_zipf_and_length_distributions(models, held_out, out_dir)
    fig_vocab_composition(models, out_dir)
    fig_akshara_preservation(models, held_out, out_dir)
    fig_difficulty_fertility_curves(models, out_dir)
    fig_tokenizer_throughput(models, held_out, out_dir)

    print("Rendering tables.md...")
    tables_path = out_dir / "tables.md"
    tables_path.write_text(render_tables_markdown(data, token_estimates), encoding="utf-8")

    written = sorted(p.name for p in out_dir.iterdir() if p.is_file())
    print(f"\nWrote {len(written)} file(s) to {out_dir}:")
    for name in written:
        print(f"  {name}")


if __name__ == "__main__":
    main()
