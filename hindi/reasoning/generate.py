"""
generate.py (hindi.reasoning)

Purpose: CLI entry point -- generates Hindi's synthetic reasoning-finetuning
dataset (comparative/transitive/ordering reasoning, see
scripts/processing/synthetic/generate_reasoning.py's module docstring),
independent of Nepali's own generation (own phrasebank, own entity pools,
own output files). Thin wrapper around the shared generator.

Output lives at hindi/reasoning/data/{train,val,test}.jsonl -- a sibling of
hindi/data/ rather than nested inside it, specifically so this small,
code-generated dataset is NOT caught by hindi/data's blanket gitignore rule
(written for the multi-GB pretraining corpus) and gets committed for grading
transparency, per the Phase 3 plan.

The leakage audit (see scripts/processing/synthetic/check_no_leakage.py) is
a hard gate here, not a soft check: if any of the three guarantees fails,
this script aborts (non-zero exit) before writing any files, so no silently-
bad data ever reaches disk.

Usage:
    uv run hindi/reasoning/generate.py
    uv run hindi/reasoning/generate.py --target-size 18000 --seed 1337
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import argparse

import scripts.processing.synthetic.phrasebank_hindi as pb
from scripts.processing.synthetic.generate_reasoning import check_no_leakage, generate_dataset, write_generation_stats, write_splits

LANG = "hindi"
DEFAULT_TARGET_SIZE = 18000
DEFAULT_SEED = 1337


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Hindi's synthetic reasoning-finetuning dataset.")
    parser.add_argument("--target-size", type=int, default=DEFAULT_TARGET_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    out_dir = _repo_root / LANG / "reasoning" / "data"

    splits = generate_dataset(pb, seed=args.seed, target_size=args.target_size)
    report = check_no_leakage(splits, pb)

    for split, examples in splits.items():
        print(f"[{LANG.upper()}] {split}: {len(examples):,} examples")
    print(f"[{LANG.upper()}] leakage report: entity_partition_ok={report.entity_partition_ok} exact_prompt_dedup_ok={report.exact_prompt_dedup_ok} structural_holdout_ok={report.structural_holdout_ok}")

    if not report.all_ok:
        print(f"[{LANG.upper()}] LEAKAGE CHECK FAILED -- aborting before writing any files.")
        print(f"[{LANG.upper()}] entity overlap counts: {report.entity_overlap_counts}")
        print(f"[{LANG.upper()}] exact-prompt overlap counts: {report.exact_prompt_overlap_counts}")
        sys.exit(1)

    write_splits(out_dir, splits)
    write_generation_stats(out_dir / "generation_stats.json", LANG, splits, report, args.seed, args.target_size)
    print(f"[{LANG.upper()}] dataset written to {out_dir}")


if __name__ == "__main__":
    main()
