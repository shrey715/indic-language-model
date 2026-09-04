"""
check_no_leakage.py (scripts.processing.synthetic)

Purpose: Standalone, re-runnable leakage audit for the committed reasoning
dataset JSONL files -- reads <lang>/reasoning/data/{train,val,test}.jsonl
directly and re-verifies the same three hard checks generate.py already
enforces inline at generation time (entity-name partition, exact-prompt
dedup, chain_5hop structural holdout). Exists so the guarantee can be
independently re-checked at any time (e.g. right before a finetuning run)
without regenerating anything -- see scripts/processing/synthetic/generate_reasoning.py's
check_no_leakage() for the actual check logic, which this only drives.

Exits non-zero (and pipelines/phase3.sh's leakage-audit run_step fails
accordingly) if any check fails.

Usage:
    uv run scripts/processing/synthetic/check_no_leakage.py --lang hindi
    uv run scripts/processing/synthetic/check_no_leakage.py --lang nepali
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import argparse
import importlib
import json

from scripts.processing.synthetic.generate_reasoning import ReasoningExample, check_no_leakage

PHRASEBANK_MODULE = {"hindi": "scripts.processing.synthetic.phrasebank_hindi", "nepali": "scripts.processing.synthetic.phrasebank_nepali"}


def load_splits(data_dir: Path) -> dict[str, list[ReasoningExample]]:
    """
    Purpose: Read committed {train,val,test}.jsonl back into ReasoningExample
        objects, for re-auditing without regenerating.
    Parameters:
        data_dir: Directory containing train.jsonl / val.jsonl / test.jsonl.
    Return: {"train": [...], "val": [...], "test": [...]}.
    """
    splits: dict[str, list[ReasoningExample]] = {}
    for split in ("train", "val", "test"):
        examples = []
        with open(data_dir / f"{split}.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    examples.append(ReasoningExample(**json.loads(line)))
        splits[split] = examples
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-audit a language's committed reasoning dataset for train/val/test leakage.")
    parser.add_argument("--lang", required=True, choices=["hindi", "nepali"])
    parser.add_argument("--data-dir", type=Path, default=None, help="Defaults to <lang>/reasoning/data")
    args = parser.parse_args()

    data_dir = args.data_dir or (_repo_root / args.lang / "reasoning" / "data")
    pb = importlib.import_module(PHRASEBANK_MODULE[args.lang])

    splits = load_splits(data_dir)
    report = check_no_leakage(splits, pb)

    print(f"[{args.lang.upper()}] entity_partition_ok={report.entity_partition_ok}  overlap_counts={report.entity_overlap_counts}")
    print(f"[{args.lang.upper()}] exact_prompt_dedup_ok={report.exact_prompt_dedup_ok}  overlap_counts={report.exact_prompt_overlap_counts}")
    print(f"[{args.lang.upper()}] structural_holdout_ok={report.structural_holdout_ok}  holdout_family={report.holdout_family!r}")

    if not report.all_ok:
        print(f"[{args.lang.upper()}] LEAKAGE AUDIT FAILED -- see counts above.")
        sys.exit(1)
    print(f"[{args.lang.upper()}] leakage audit passed: all three checks OK.")


if __name__ == "__main__":
    main()
