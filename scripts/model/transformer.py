"""
transformer.py (scripts.model)

Purpose: From-scratch decoder-only Pre-LN Transformer language model, shared
by both languages' training/eval entry points (<lang>/train/pretrain.py,
<lang>/eval/*.py). Built entirely from PyTorch primitives (nn.Linear,
nn.Embedding, nn.LayerNorm, nn.Dropout) -- nn.Transformer* and any
HuggingFace model class are disallowed by the assignment. Architecture is
identical for both languages (same ModelConfig defaults); only the
vocabulary, weights, and checkpoints differ per language -- this module is
shared code, not shared data or shared weights.

Design choices:
  - Pre-LN (LayerNorm applied before, not after, each sublayer): more stable
    gradients at this depth without a learning-rate-warmup-only workaround.
  - Learned absolute positional embeddings (not RoPE/sinusoidal): per the
    assignment's fixed spec. Trades extrapolation past max_seq_len for
    simplicity -- context length is hard-capped at max_seq_len as a result.
  - Tied input/output embeddings (lm_head.weight is tok_emb.weight, not a
    copy): saves vocab_size * d_model parameters and is standard practice at
    this model scale.
  - use_pos_emb on ModelConfig: exists purely for the bonus ablation (train
    the same architecture with positional information removed). Kept as a
    flag on the one model class rather than a second file so the ablation
    reuses the entire training/eval pipeline unchanged.
  - return_attn_layer on forward(): lets scripts/eval/attention_metrics.py
    pull post-softmax attention weights for a single requested layer (or all
    layers via -1) without hooks or monkey-patching.

Usage:
    from scripts.model.transformer import ModelConfig, MonolingualDecoderLM
    config = ModelConfig(vocab_size=8192)
    model = MonolingualDecoderLM(config)
    logits, attn_maps = model(idx)
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    """
    Purpose: Fixed architecture hyperparameters, identical for Model H
        (Hindi) and Model L (Nepali) except vocab_size (both use |V|=8192
        per Phase 1, so even that matches in practice). Per-language entry
        points construct one of these from <lang>/configs/config.py.

        Depth/width trade-off: the assignment targets ~25M params
        (approximately). d_model=512/d_ff=2048/n_heads=8 at n_layers=6 lands
        at 23,371,776 (~6.5% under); going to n_layers=7 (all else unchanged)
        lands at 26,524,160 (~6.1% over) -- chosen over widening d_model or
        d_ff because depth is the more parameter-efficient lever at this
        scale (each added layer costs a fixed ~3.15M regardless of model
        width, vs. widening which grows embedding/positional costs
        quadratically-ish through d_model), and more layers gives a richer
        early/middle/late split for the attention analysis in Phase 2/3.
    """

    vocab_size: int = 8192
    max_seq_len: int = 512
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 7
    d_ff: int = 2048
    dropout: float = 0.1
    tie_weights: bool = True
    use_pos_emb: bool = True  # False only for the bonus no-positional-embedding ablation


class CausalSelfAttention(nn.Module):
    """
    Purpose: Multi-head scaled dot-product self-attention with an additive
        causal mask, implemented from raw nn.Linear projections (no
        nn.MultiheadAttention).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.d_model % config.n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.d_k = config.d_model // config.n_heads

        self.w_q = nn.Linear(config.d_model, config.d_model)
        self.w_k = nn.Linear(config.d_model, config.d_model)
        self.w_v = nn.Linear(config.d_model, config.d_model)
        self.w_o = nn.Linear(config.d_model, config.d_model)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.proj_dropout = nn.Dropout(config.dropout)

        # Additive causal mask: 0 where j <= i (attend), -inf where j > i (blocked).
        mask = torch.triu(torch.full((config.max_seq_len, config.max_seq_len), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        """
        Purpose: Run causal multi-head attention over x.
        Parameters:
            x: (B, T, d_model) input, already layer-normed by the caller.
            return_attn: If True, also return the post-softmax attention
                weights (pre-dropout) for analysis.
        Return: (output: (B, T, d_model), attn_weights or None)
        """
        B, T, C = x.shape
        q = self.w_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)  # (B, h, T, d_k)
        k = self.w_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)  # (B, h, T, T)
        scores = scores + self.causal_mask[:T, :T]
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights_drop = self.attn_dropout(attn_weights)

        context = torch.matmul(attn_weights_drop, v)  # (B, h, T, d_k)
        context = context.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj_dropout(self.w_o(context))

        return out, (attn_weights if return_attn else None)


class TransformerBlock(nn.Module):
    """
    Purpose: One Pre-LN Transformer block: x = x + Attn(LN(x)); x = x + FFN(LN(x)).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        attn_out, weights = self.attn(self.ln1(x), return_attn=return_attn)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, weights


class MonolingualDecoderLM(nn.Module):
    """
    Purpose: Decoder-only Transformer language model for one language.
        "Monolingual" is the point -- each language gets its own instance,
        own weights, own checkpoint, trained on its own binarized corpus;
        nothing is shared across the Hindi and Nepali instances at runtime.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        if config.use_pos_emb:
            self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        else:
            self.pos_emb = None
        self.drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """
        Purpose: Standard GPT-style initialization (N(0, 0.02) for weights,
            zeros for biases, identity affine for LayerNorm).
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if hasattr(module, "bias") and module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(self, idx: torch.Tensor, return_attn_layer: int | None = None):
        """
        Purpose: Compute next-token logits for a batch of token-id sequences.
        Parameters:
            idx: (B, T) int64 token ids, T <= config.max_seq_len.
            return_attn_layer: If set, also return that layer's attention
                weights (0-indexed), or every layer's if -1. None returns no
                attention maps (the common case during training).
        Return: (logits: (B, T, vocab_size), attn_maps: dict[str, Tensor])
        """
        B, T = idx.shape
        assert T <= self.config.max_seq_len, f"Sequence length {T} exceeds max_seq_len {self.config.max_seq_len}"

        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
            x = x + self.pos_emb(pos)
        x = self.drop(x)

        attn_maps = {}
        for i, block in enumerate(self.blocks):
            need_attn = return_attn_layer is not None and (return_attn_layer == i or return_attn_layer == -1)
            x, w = block(x, return_attn=need_attn)
            if need_attn:
                attn_maps[f"layer_{i}"] = w

        logits = self.lm_head(self.ln_f(x))
        return logits, attn_maps

    def num_parameters(self, exclude_tied: bool = False) -> int:
        """
        Purpose: Total trainable parameter count, for the parameter-budget
            verification the assignment requires.
        Parameters:
            exclude_tied: If True, don't double-count lm_head.weight when
                it's tied to tok_emb.weight (they're the same tensor either
                way, so numel() already avoids double-counting via a set on
                parameter identity -- this flag is only relevant if
                tie_weights=False and a caller still wants the untied-head
                contribution excluded).
        Return: Parameter count (int).
        """
        seen = set()
        total = 0
        for p in self.parameters():
            if id(p) in seen:
                continue
            if exclude_tied and self.config.tie_weights and p is self.lm_head.weight:
                continue
            seen.add(id(p))
            total += p.numel()
        return total

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None) -> torch.Tensor:
        """
        Purpose: Autoregressive sampling for generation-quality evaluation.
        Parameters:
            idx: (B, T) prompt token ids.
            max_new_tokens: Number of tokens to generate.
            temperature: Softmax temperature; temperature -> 0 behaves as
                greedy (use a small positive value, e.g. 1e-4, not exactly 0).
            top_k: If set, restrict sampling to the top-k logits.
        Return: (B, T + max_new_tokens) token ids.
        """
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.max_seq_len else idx[:, -self.config.max_seq_len :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-4)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
