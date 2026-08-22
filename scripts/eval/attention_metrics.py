"""
attention_metrics.py (scripts.eval)

Purpose: Extract per-head attention weights from a trained model at
requested layers and compute entropy/distance summary statistics, plus
render heatmap figures. extract_and_plot's heatmap axes are token
*positions* (0..T-1) over a full held-out document, not decoded subword
text -- that's what the entropy/distance metrics in report.tex are
computed from, and a 100-500 token axis is illegible with real labels
regardless of font. plot_token_attention instead renders a short,
hand-picked example sentence with real decoded-token tick labels, using a
bundled Noto Sans Devanagari font (report/phase2/figures/assets/) since
matplotlib's default font has no Devanagari glyphs.

Usage:
    from scripts.eval.attention_metrics import compute_attention_metrics, extract_and_plot, plot_token_attention
    entropy, distance = compute_attention_metrics(attn_weights)
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import sentencepiece as spm
import torch
from matplotlib.font_manager import FontProperties

from scripts.model.transformer import MonolingualDecoderLM

EARLY_MIDDLE_LATE_LAYERS = (0, 3, 6)  # of the spec's 7-layer stack (0-indexed, last layer is 6)
DEVANAGARI_FONT_PATH = _repo_root / "report" / "phase2" / "figures" / "assets" / "NotoSansDevanagari.ttf"

sns.set_theme(style="white", context="notebook", font_scale=1.0)


def compute_attention_metrics(attn_weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Purpose: Per-head average entropy and average attention distance over a
        batch of attention weight matrices.
    Parameters:
        attn_weights: (B, h, T, T) post-softmax attention weights.
    Return: (entropy: (h,), distance: (h,)) -- entropy in bits (log2),
        distance in token positions.
    """
    B, h, T, _ = attn_weights.shape
    eps = 1e-12
    entropy = -torch.sum(attn_weights * torch.log2(attn_weights + eps), dim=-1)  # (B, h, T)
    avg_entropy = entropy.mean(dim=(0, 2))  # (h,)

    pos_i = torch.arange(T, device=attn_weights.device).view(1, 1, T, 1)
    pos_j = torch.arange(T, device=attn_weights.device).view(1, 1, 1, T)
    dist_matrix = (pos_i - pos_j).clamp(min=0).float()  # (1, 1, T, T)
    avg_dist = (attn_weights * dist_matrix).sum(dim=-1).mean(dim=(0, 2))  # (h,)

    return avg_entropy, avg_dist


def extract_layer_attention(model: MonolingualDecoderLM, idx: torch.Tensor, layer: int) -> torch.Tensor:
    """
    Purpose: One forward pass returning a single layer's attention weights.
    Parameters:
        model: Loaded MonolingualDecoderLM in eval mode.
        idx: (B, T) token ids.
        layer: 0-indexed layer to extract.
    Return: (B, h, T, T) attention weights.
    """
    model.eval()
    with torch.no_grad():
        _, attn_maps = model(idx, return_attn_layer=layer)
    return attn_maps[f"layer_{layer}"]


def plot_head_heatmap(attn_weights: torch.Tensor, head: int, layer: int, ax: plt.Axes) -> None:
    """
    Purpose: Render one head's (T, T) attention matrix as a heatmap onto
        the given axes (position-indexed, see module docstring). Color
        scale is clipped to the 99th percentile rather than the panel's
        raw max: causal masking forces query position 0 to a trivial
        weight of exactly 1.0 (only one valid key), which otherwise pins
        vmax near 1.0 for every panel and crushes the visible contrast in
        the rest of the matrix, where weights are spread over up to T
        keys and rarely exceed ~0.1 even when meaningfully concentrated.
    Parameters:
        attn_weights: (B, h, T, T); the first batch element is plotted.
        head: Head index to plot.
        layer: Layer index, used only for the axes title.
        ax: Matplotlib axes to draw into.
    Return: None.
    """
    matrix = attn_weights[0, head].detach().cpu().numpy()
    vmax = max(np.percentile(matrix, 99), 1e-6)
    tick_stride = max(1, matrix.shape[0] // 10)  # ~10 labeled ticks regardless of T
    sns.heatmap(
        matrix, ax=ax, cmap="viridis", vmin=0.0, vmax=vmax, square=False,
        xticklabels=tick_stride, yticklabels=tick_stride, cbar_kws={"shrink": 0.85, "label": "attention weight"},
    )
    ax.set_title(f"layer {layer}, head {head}")
    ax.set_xlabel("key position")
    ax.set_ylabel("query position")


def extract_and_plot(model: MonolingualDecoderLM, idx: torch.Tensor, out_path: Path, layers: tuple[int, ...] = EARLY_MIDDLE_LATE_LAYERS, heads_to_show: int = 4) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """
    Purpose: For each layer in `layers`, extract attention weights for one
        example sequence, compute per-head entropy/distance, and render a
        heatmap figure for the first `heads_to_show` heads.
    Parameters:
        model: Loaded MonolingualDecoderLM in eval mode.
        idx: (1, T) token ids for the example sequence to visualize.
        out_path: Destination .png path for the combined figure.
        layers: Which layers to extract (default: early/middle/late).
        heads_to_show: Number of heads to render per layer (all heads are
            still included in the returned entropy/distance summary).
    Return: {layer: (entropy: (h,), distance: (h,))} for every requested layer.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    fig, axes = plt.subplots(len(layers), heads_to_show, figsize=(4 * heads_to_show, 4 * len(layers)))
    if len(layers) == 1:
        axes = axes.reshape(1, -1)

    for row, layer in enumerate(layers):
        attn_weights = extract_layer_attention(model, idx, layer)
        entropy, distance = compute_attention_metrics(attn_weights)
        results[layer] = (entropy, distance)
        for col in range(heads_to_show):
            plot_head_heatmap(attn_weights, head=col, layer=layer, ax=axes[row, col])

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return results


def plot_token_attention(
    model: MonolingualDecoderLM,
    tokenizer: spm.SentencePieceProcessor,
    sentence: str,
    out_path: Path,
    layers: tuple[int, ...] = EARLY_MIDDLE_LATE_LAYERS,
    device: str = "cuda:0",
) -> None:
    """
    Purpose: Render one head-averaged attention heatmap per requested layer
        for a single short sentence, with real decoded-subword tick labels
        on both axes -- legible word/token-level attention, complementing
        extract_and_plot's position-indexed full-document heatmaps. SentencePiece's
        word-boundary marker ("▁") is rendered as a leading space, matching how
        it reads in running text.
    Parameters:
        model: Loaded MonolingualDecoderLM in eval mode.
        tokenizer: The language's SentencePieceProcessor.
        sentence: Short example sentence to tokenize and visualize.
        out_path: Destination .png path.
        layers: Which layers to render, one head-averaged panel each.
        device: e.g. "cuda:0".
    Return: None.
    """
    ids = tokenizer.encode(sentence, out_type=int)
    pieces = [tokenizer.id_to_piece(i).replace("▁", " ") for i in ids]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    font = FontProperties(fname=str(DEVANAGARI_FONT_PATH)) if DEVANAGARI_FONT_PATH.exists() else None

    fig, axes = plt.subplots(1, len(layers), figsize=(5.5 * len(layers), 5.5))
    if len(layers) == 1:
        axes = [axes]

    for ax, layer in zip(axes, layers):
        attn_weights = extract_layer_attention(model, idx, layer)  # (1, h, T, T)
        matrix = attn_weights[0].mean(dim=0).detach().cpu().numpy()  # head-averaged (T, T)
        vmax = max(np.percentile(matrix, 99), 1e-6)
        sns.heatmap(
            matrix, ax=ax, cmap="viridis", vmin=0.0, vmax=vmax, square=True, linewidths=0.3, linecolor="white",
            xticklabels=pieces, yticklabels=pieces, cbar_kws={"shrink": 0.8, "label": "attention weight"},
        )
        ax.set_xticklabels(ax.get_xticklabels(), fontproperties=font, rotation=90, fontsize=12)
        ax.set_yticklabels(ax.get_yticklabels(), fontproperties=font, rotation=0, fontsize=12)
        ax.set_title(f"layer {layer} (head-averaged)")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
