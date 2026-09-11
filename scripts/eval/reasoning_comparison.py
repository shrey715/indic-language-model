"""
reasoning_comparison.py (scripts.eval)

Purpose: Cross-language Model H vs Model L reasoning-quality comparison,
read from each language's hindi/eval/reasoning_results.json and
nepali/eval/reasoning_results.json (written by <lang>/eval/run_reasoning_eval.py).
Runs directly (not through a <lang>/eval/ thin wrapper) since a comparison
is inherently cross-language -- mirrors scripts/eval/resource_comparison.py's
same pattern.

Usage:
    uv run scripts/eval/reasoning_comparison.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import json

from scripts.common.paths import get_repo_root

LANGS = ["hindi", "nepali"]


def _load_results(lang: str, repo_root: Path) -> dict | None:
    path = repo_root / lang / "eval" / "reasoning_results.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def render_comparison_table(results_by_lang: dict[str, dict]) -> str:
    """
    Purpose: Render a markdown table comparing pretrained-vs-finetuned exact
        match (overall + per-template-family) across languages, for
        report/phase3/figures/reasoning_comparison.md.
    Parameters:
        results_by_lang: {lang: reasoning_results.json contents}.
    Return: Full markdown table as a string.
    """
    langs = list(results_by_lang.keys())
    lines = ["| Metric | " + " | ".join(f"{lang.capitalize()} (pretrained)" for lang in langs) + " | " + " | ".join(f"{lang.capitalize()} (finetuned)" for lang in langs) + " |"]
    lines.append("|---" * (2 * len(langs) + 1) + "|")

    def row(label: str, fn) -> str:
        pretrained_cells = [fn(results_by_lang[lang]["pretrained"]) for lang in langs]
        finetuned_cells = [fn(results_by_lang[lang]["finetuned"]) for lang in langs]
        return f"| {label} | " + " | ".join(pretrained_cells) + " | " + " | ".join(finetuned_cells) + " |"

    lines.append(row("Overall exact-match", lambda r: f"{r['exact_match']:.3f}"))

    all_families = sorted({family for lang_results in results_by_lang.values() for family in lang_results["pretrained"]["per_family"]})
    for family in all_families:
        lines.append(row(f"  {family} exact-match", lambda r, family=family: f"{r['per_family'].get(family, float('nan')):.3f}" if family in r["per_family"] else "n/a"))

    lines.append(row("n test examples", lambda r: f"{r['n_examples']:,}"))

    # Restricted (answer-constrained, teacher-forced) scoring, if present -- see
    # scripts/eval/eval_reasoning.py's predict_all_restricted. Older
    # reasoning_results.json files predate this metric, so skip the row
    # entirely rather than rendering "n/a" everywhere if any language lacks it.
    if all("pretrained_restricted" in results_by_lang[lang] and "finetuned_restricted" in results_by_lang[lang] for lang in langs):
        def restricted_row(label: str, fn) -> str:
            pretrained_cells = [fn(results_by_lang[lang]["pretrained_restricted"]) for lang in langs]
            finetuned_cells = [fn(results_by_lang[lang]["finetuned_restricted"]) for lang in langs]
            return f"| {label} | " + " | ".join(pretrained_cells) + " | " + " | ".join(finetuned_cells) + " |"

        lines.append(restricted_row("Overall exact-match (answer-restricted)", lambda r: f"{r['exact_match']:.3f}"))

    return "\n".join(lines)


def main() -> None:
    repo_root = get_repo_root()
    results_by_lang = {}
    for lang in LANGS:
        results = _load_results(lang, repo_root)
        if results is None:
            print(f"[{lang.upper()}] no reasoning_results.json found yet -- run <lang>/eval/run_reasoning_eval.py first.")
            continue
        results_by_lang[lang] = results
        print(f"[{lang.upper()}] pretrained={results['pretrained']['exact_match']:.3f} finetuned={results['finetuned']['exact_match']:.3f}")

    if len(results_by_lang) < 2:
        print("Reasoning comparison needs both languages' reasoning_results.json -- skipping table until both have been evaluated.")
        return

    table_md = render_comparison_table(results_by_lang)
    out_dir = repo_root / "report" / "phase3" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reasoning_comparison.md").write_text(table_md + "\n", encoding="utf-8")
    print(f"Reasoning comparison table written to {out_dir / 'reasoning_comparison.md'}")


if __name__ == "__main__":
    main()
