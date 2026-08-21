"""
config.py (nepali.configs)

Purpose: Nepali's Phase 2 configuration -- mirrors hindi/configs/config.py
exactly except LANG and the resolved paths (see that module's docstring for
the full rationale). Architecture and training recipe are shared across
languages per the assignment spec; data, weights, and checkpoints are not.

Usage:
    from nepali.configs.config import LANG, VOCAB_SIZE, get_model_config, get_train_config, get_paths
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

from scripts.common.paths import get_repo_root
from scripts.model.transformer import ModelConfig
from scripts.train.pretrain import TrainConfig

LANG = "nepali"
VOCAB_SIZE = 8192  # Phase 1's chosen |V| for both languages -- see report/phase1/figures/tables.md
TOKENIZER_MODEL_NAME = f"{LANG}_bpe_{VOCAB_SIZE}.model"


def get_model_config() -> ModelConfig:
    """
    Purpose: Nepali's architecture config -- all fields but vocab_size use
        ModelConfig's defaults (shared across both languages by design).
    """
    return ModelConfig(vocab_size=VOCAB_SIZE)


def get_train_config(max_steps: int | None = None) -> TrainConfig:
    """
    Purpose: Nepali's training-loop config. max_steps defaults to
        TrainConfig's placeholder; pass the value computed by
        scripts.train.pretrain.recommend_max_steps (from nepali's measured
        binarized token count) to use the real, corpus-derived budget.
    """
    config = TrainConfig()
    if max_steps is not None:
        config.max_steps = max_steps
    return config


def get_paths(repo_root: Path | None = None) -> dict[str, Path]:
    """
    Purpose: Every filesystem path nepali/train/*.py and nepali/eval/*.py
        need, resolved from repo_root -- the single place these paths are
        defined for Nepali.
    Parameters:
        repo_root: Optional override; defaults to get_repo_root().
    Return: Dict of named paths (see keys below).
    """
    root = repo_root or get_repo_root()
    lang_dir = root / LANG
    return {
        "tokenizer_model": lang_dir / "tokenizer" / "models" / TOKENIZER_MODEL_NAME,
        "train_jsonl": lang_dir / "data" / "processed" / "train" / "train.jsonl",
        "val_jsonl": lang_dir / "data" / "processed" / "val" / "val.jsonl",
        "test_jsonl": lang_dir / "data" / "processed" / "test" / "test.jsonl",
        "binarized_dir": lang_dir / "data" / "binarized",
        "meta_json": lang_dir / "data" / "binarized" / "meta.json",
        "checkpoint_dir": lang_dir / "train" / "checkpoints",
        "log_dir": lang_dir / "train" / "logs",
    }
