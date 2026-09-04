"""
config.py (hindi.configs)

Purpose: Hindi's Phase 2 configuration -- resolves every path (tokenizer,
binarized data, checkpoints, logs) and builds the ModelConfig/TrainConfig
used by hindi/train/*.py and hindi/eval/*.py. Nearly identical to
nepali/configs/config.py by design (the architecture and training recipe
are shared across languages per the assignment spec); only LANG and the
resolved paths differ, keeping each language's data/weights/checkpoints
fully independent (constraint 1: no shared data, vocab, or weights).

Usage:
    from scripts.common.paths import get_repo_root
    import sys, importlib
    ... (thin wrappers import this module directly, e.g.:)
    from hindi.configs.config import LANG, VOCAB_SIZE, get_model_config, get_train_config, get_paths
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import yaml

from scripts.common.paths import get_repo_root
from scripts.model.transformer import ModelConfig
from scripts.train.finetune import FinetuneConfig
from scripts.train.pretrain import TrainConfig

LANG = "hindi"
VOCAB_SIZE = 8192  # Phase 1's chosen |V| for both languages -- see report/phase1/figures/tables.md
TOKENIZER_MODEL_NAME = f"{LANG}_bpe_{VOCAB_SIZE}.model"
CONFIG_YAML_PATH = Path(__file__).resolve().parent / "config.yaml"


def _load_yaml_config() -> dict:
    """
    Purpose: Read config.yaml -- the assignment's required per-language
        "config file" recording every architecture/training hyperparameter
        in one human-editable place, rather than only as Python dataclass
        defaults.
    Return: The parsed YAML, a dict with "model" and "train" keys.
    """
    with open(CONFIG_YAML_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_model_config() -> ModelConfig:
    """
    Purpose: Hindi's architecture config, loaded from config.yaml.
    """
    return ModelConfig(**_load_yaml_config()["model"])


def get_train_config(max_steps: int | None = None) -> TrainConfig:
    """
    Purpose: Hindi's training-loop config, loaded from config.yaml.
        max_steps isn't in the yaml (it's corpus-derived at runtime, see
        scripts.train.pretrain.recommend_max_steps) -- pass the value
        computed from hindi's measured binarized token count to use the
        real, corpus-derived budget instead of TrainConfig's placeholder.
    """
    train_yaml = dict(_load_yaml_config()["train"])
    train_yaml["betas"] = tuple(train_yaml["betas"])
    config = TrainConfig(**train_yaml)
    if max_steps is not None:
        config.max_steps = max_steps
    return config


def get_finetune_config() -> FinetuneConfig:
    """
    Purpose: Hindi's Phase 3 reasoning-finetuning config, loaded from
        config.yaml's `finetune:` block -- mirrors get_train_config's pattern.
    """
    finetune_yaml = dict(_load_yaml_config()["finetune"])
    finetune_yaml["betas"] = tuple(finetune_yaml["betas"])
    return FinetuneConfig(**finetune_yaml)


def get_paths(repo_root: Path | None = None) -> dict[str, Path]:
    """
    Purpose: Every filesystem path hindi/train/*.py and hindi/eval/*.py
        need, resolved from repo_root -- the single place these paths are
        defined for Hindi.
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
        "reasoning_dir": lang_dir / "reasoning" / "data",
        "reasoning_train_jsonl": lang_dir / "reasoning" / "data" / "train.jsonl",
        "reasoning_val_jsonl": lang_dir / "reasoning" / "data" / "val.jsonl",
        "reasoning_test_jsonl": lang_dir / "reasoning" / "data" / "test.jsonl",
        "reasoning_stats_json": lang_dir / "reasoning" / "data" / "generation_stats.json",
        "finetune_checkpoint_dir": lang_dir / "train" / "checkpoints_finetune",
        "finetune_log_dir": lang_dir / "train" / "logs_finetune",
    }
