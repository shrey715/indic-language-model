"""
generate_reasoning.py (scripts.processing.synthetic)

Purpose: Language-agnostic core for Phase 3's synthetic reasoning-finetuning
dataset -- comparative and transitive/ordering reasoning over named entities
("X is taller than Y", "given A>B and B>C, who is smallest?"). Ground truth
is never hand-labeled: every example's `answer` is derived by
derive_ground_truth() from the same underlying (entities, values) relation
data used to render the `prompt` text, so correctness is structural. Per-
language vocabulary (entity-name pools, comparative adjectives, sentence
templates) lives in phrasebank_hindi.py / phrasebank_nepali.py -- this module
knows nothing about either language's grammar, only the template-family
logic and leakage bookkeeping shared by both.

Two independent generalization checks are built into the split logic itself
(not just documented after the fact):
  - Entity-name partition: each domain's name pool is split into disjoint
    train/val/test subsets up front (see partition_pool()); every example's
    entities are drawn only from its own split's subset.
  - Structural holdout: the CHAIN_5HOP_HOLDOUT_FAMILY is generated only for
    "test", never for "train"/"val", so test measures generalization to an
    unseen reasoning structure, not just unseen names within trained patterns.

check_no_leakage() re-verifies both of these (plus exact-prompt-string
dedup across splits) as a hard, machine-checked gate -- see this package's
check_no_leakage.py for the standalone re-runnable audit entry point, and
generate.py (the per-language thin wrapper) for where this gate aborts
generation.

Usage:
    from scripts.processing.synthetic.generate_reasoning import generate_dataset, write_splits, write_generation_stats
    import scripts.processing.synthetic.phrasebank_hindi as pb
    splits = generate_dataset(pb, seed=1337, target_size=18000)
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import json
import random
import time
from dataclasses import asdict, dataclass
from types import ModuleType

# Families that use only relation order (no explicit numeric value stated).
SYMBOLIC_FAMILIES = ("pairwise_symbolic", "transitive_3", "chain_4hop", "chain_5hop")
# Families that state explicit numeric attribute values, so a genuine "equal" case is possible.
NUMERIC_FAMILIES = ("pairwise_numeric", "numeric_multi")
ALL_FAMILIES = SYMBOLIC_FAMILIES + NUMERIC_FAMILIES

# Held out of train/val entirely, present only in test -- see module docstring.
CHAIN_5HOP_HOLDOUT_FAMILY = "chain_5hop"

FAMILY_N_ENTITIES = {
    "pairwise_symbolic": 2,
    "pairwise_numeric": 2,
    "transitive_3": 3,
    "chain_4hop": 4,
    "chain_5hop": 5,
    "numeric_multi": (3, 4),  # sampled per-example
}

SPLITS = ("train", "val", "test")
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
# Additional test-only examples for the structural holdout, on top of the
# shared-family test share above -- so "test" measures both unseen names
# (shared families) and an unseen structure (chain_5hop), reported separately.
HOLDOUT_FRACTION_OF_TARGET = 0.10

TIE_PROBABILITY = 0.12  # within numeric families only


@dataclass
class DomainWords:
    """
    Purpose: One attribute domain's language-specific vocabulary, supplied
        by each phrasebank module -- the only place a domain's adjective/
        noun/unit words live, so generate_reasoning.py never touches raw
        Hindi/Nepali strings itself.
    """

    entity_kind: str  # which ENTITY_POOLS key this domain draws names from ("person" | "item" | "place")
    unit: str  # numeric-family unit word (e.g. "साल" / "वर्ष")
    value_range: tuple[int, int]  # inclusive numeric range for numeric families


def _choose_ordering_question(n: int, rng: random.Random) -> tuple[str, tuple[int, int] | None]:
    """
    Purpose: Decide which question a symbolic-ordering example (no explicit
        numeric values) asks, generic across all four ordering families --
        kept out of the phrasebank so question-selection logic can't drift
        between languages.
    Parameters:
        n: Number of entities in the example.
        rng: Seeded Random instance.
    Return: (question_kind, target) -- target is only set for "pairwise".
    """
    if n == 2:
        return rng.choice(["max", "min"]), None
    if n == 3:
        return rng.choice(["max", "min", "mid"]), None
    # n in (4, 5): favor genuine multi-hop (non-adjacent pairwise) questions,
    # per the design goal that chain families test real chaining, not just a
    # single stated fact -- but still mix in max/min for variety.
    choice = rng.choice(["pairwise", "pairwise", "max", "min"])
    if choice == "pairwise":
        non_adjacent = [(i, j) for i in range(n) for j in range(i + 2, n)]
        return "pairwise", rng.choice(non_adjacent)
    return choice, None


def _choose_numeric_question(n: int, force_tie: bool, rng: random.Random) -> tuple[str, tuple[int, int] | None]:
    """
    Purpose: Decide which question a numeric example (explicit values,
        possible ties) asks. Tie examples always get an explicit equality
        question targeting the tied pair -- asking "who is max" over a tied
        pair would be ambiguous ground truth, so that combination is never produced.
    Parameters:
        n: Number of entities.
        force_tie: Whether this example's values include a deliberate tie
            (see _gen_numeric) -- if True, the tied pair is always (0, 1)
            by construction of the caller.
        rng: Seeded Random instance.
    Return: (question_kind, target) -- target is set for "pairwise"/"equal".
    """
    if force_tie:
        return "equal", (0, 1)
    if n == 2:
        return rng.choice(["max", "min"]), None
    choice = rng.choice(["max", "min", "pairwise"])
    if choice == "pairwise":
        i, j = rng.sample(range(n), 2)
        return "pairwise", (i, j)
    return choice, None


@dataclass
class ReasoningExample:
    """
    Purpose: One (prompt, answer) finetuning example with enough metadata to
        drive leakage auditing, per-template-family accuracy breakdown, and
        the report's dataset-composition table -- never re-derived from the
        prompt string itself.
    """

    id: str
    template_family: str
    domain: str
    n_entities: int
    entities: list[str]
    values: list[float] | None
    unit: str | None
    question_kind: str  # "max" | "min" | "mid" | "pairwise" | "equal" -- kept so answer can be independently re-derived and audited
    target: list[int] | None  # index pair into `entities`, for "pairwise"/"equal"
    prompt: str
    answer: str
    split: str


@dataclass
class LeakageReport:
    """
    Purpose: The three hard leakage checks' verified results (pass/fail +
        the actual counts backing each verdict), written into
        generation_stats.json and quoted verbatim in the report -- never
        asserted without the numbers. See check_no_leakage().
    """

    entity_partition_ok: bool
    entity_overlap_counts: dict[str, int]  # "{domain}:{split_a}-{split_b}" -> overlap count
    exact_prompt_dedup_ok: bool
    exact_prompt_overlap_counts: dict[str, int]  # "{split_a}-{split_b}" -> overlap count
    structural_holdout_ok: bool
    holdout_family: str

    @property
    def all_ok(self) -> bool:
        return self.entity_partition_ok and self.exact_prompt_dedup_ok and self.structural_holdout_ok


_DEVANAGARI_DIGITS = "०१२३४५६७८९"


def to_devanagari_digits(value: int) -> str:
    """
    Purpose: Render an integer using Devanagari numerals rather than Arabic
        ones -- both languages' tokenizers learned real multi-digit BPE
        merges for Devanagari digit sequences (e.g. year fragments like
        "२०२१") from the actual pretraining corpus, but zero merges for
        Arabic digits (confirmed by inspecting the trained vocab files: the
        corpus overwhelmingly writes numbers in Devanagari numerals, not
        Arabic ones). Rendering finetuning-time numbers in Arabic numerals
        would hand the model token sequences it never saw during
        pretraining (falling back to raw single-byte tokens per digit)
        instead of the merged, pretraining-frequent tokens it already has
        some learned representation for -- a real train/finetune
        distribution mismatch, not just a stylistic choice.
    Parameters:
        value: A non-negative integer.
    Return: The value's digits as Devanagari numeral characters (e.g. 1887 -> "१८८७").
    """
    return "".join(_DEVANAGARI_DIGITS[int(d)] for d in str(value))


def partition_pool(names: list[str], seed: int, train_frac: float = 0.6, val_frac: float = 0.2) -> dict[str, list[str]]:
    """
    Purpose: Split one entity-name pool into disjoint train/val/test subsets
        up front, by name -- not by example -- so no name that ever appears
        in train can appear in val/test (the primary leakage-avoidance
        mechanism, see module docstring). Deterministic given `seed`.
    Parameters:
        names: The full pool of candidate names/items for one domain.
        seed: RNG seed for the shuffle (independent of the example-generation seed).
        train_frac, val_frac: Fraction of the pool assigned to train/val;
            the remainder goes to test.
    Return: {"train": [...], "val": [...], "test": [...]}, disjoint, covering all of `names`.
    """
    shuffled = list(names)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = round(n * train_frac)
    n_val = round(n * val_frac)
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def derive_ground_truth(entities: list[str], values: list[float] | None, question_kind: str, tie_word: str, target: tuple[int, int] | None = None) -> str:
    """
    Purpose: Single source of truth for an example's answer, derived
        structurally from (entities, values) rather than hand-labeled --
        both the prompt text and the answer are rendered from this same
        relation data by the caller, so the two can never drift apart.

        For symbolic families (values=None), `entities` is required to
        already be in strictly-descending relation order (entities[0] is
        the "most", entities[-1] the "least") -- the family generators
        below build it that way. For numeric families, order in `entities`
        is arbitrary and rank is computed from `values` directly.
    Parameters:
        entities: Entity names involved, in the family-specific order described above.
        values: Aligned numeric values, or None for symbolic-only families.
        question_kind: One of "max", "min", "mid" (n==3 only), "pairwise"
            (requires `target`), "equal" (requires `target`, numeric only).
        tie_word: The language's fixed "equal" answer word (used only for question_kind=="equal").
        target: (i, j) index pair into `entities`, required for "pairwise"/"equal".
    Return: The answer string -- always an entity name or `tie_word` (never a number).
    """
    if question_kind == "equal":
        return tie_word
    if question_kind == "max":
        if values is not None:
            return entities[max(range(len(entities)), key=lambda i: values[i])]
        return entities[0]
    if question_kind == "min":
        if values is not None:
            return entities[min(range(len(entities)), key=lambda i: values[i])]
        return entities[-1]
    if question_kind == "mid":
        assert len(entities) == 3, "question_kind='mid' is only defined for 3-entity examples"
        return entities[1]
    if question_kind == "pairwise":
        assert target is not None, "question_kind='pairwise' requires a target index pair"
        i, j = target
        if values is not None:
            return entities[i] if values[i] > values[j] else entities[j]
        # Symbolic: entities is strictly descending, so the lower index outranks the higher index.
        return entities[min(i, j)]
    raise ValueError(f"unknown question_kind: {question_kind!r}")


def _sample_distinct(pool: list[str], k: int, rng: random.Random) -> list[str]:
    return rng.sample(pool, k)


def _gen_pairwise_symbolic(pb: ModuleType, domain: str, split_pool: list[str], rng: random.Random, idx: int, split: str) -> ReasoningExample:
    winner, loser = _sample_distinct(split_pool, 2, rng)
    entities = [winner, loser]  # strictly descending: winner is "more ADJ" than loser
    question_kind, target = _choose_ordering_question(2, rng)
    prompt = pb.render_ordering_prompt(domain, entities, question_kind, target, rng)
    answer = derive_ground_truth(entities, None, question_kind, pb.TIE_WORD, target)
    return ReasoningExample(
        id=f"{pb.LANG_PREFIX}_pairwise_symbolic_{domain}_{idx:06d}", template_family="pairwise_symbolic", domain=domain,
        n_entities=2, entities=entities, values=None, unit=None,
        question_kind=question_kind, target=list(target) if target else None,
        prompt=prompt, answer=answer, split=split,
    )


def _gen_ordering_chain(pb: ModuleType, family: str, domain: str, split_pool: list[str], rng: random.Random, idx: int, split: str) -> ReasoningExample:
    n = 3 if family == "transitive_3" else FAMILY_N_ENTITIES[family]
    # There's no independent numeric fact behind a symbolic family -- the sampled
    # order *is* the relation: entities[0] > entities[1] > ... > entities[-1] by
    # definition, and the phrasebank's rendered statement text must state exactly
    # that chain (see render_ordering_prompt in each phrasebank module).
    entities = _sample_distinct(split_pool, n, rng)
    question_kind, target = _choose_ordering_question(n, rng)
    prompt = pb.render_ordering_prompt(domain, entities, question_kind, target, rng)
    answer = derive_ground_truth(entities, None, question_kind, pb.TIE_WORD, target)
    return ReasoningExample(
        id=f"{pb.LANG_PREFIX}_{family}_{domain}_{idx:06d}", template_family=family, domain=domain,
        n_entities=n, entities=entities, values=None, unit=None,
        question_kind=question_kind, target=list(target) if target else None,
        prompt=prompt, answer=answer, split=split,
    )


def _gen_numeric(pb: ModuleType, family: str, domain: str, split_pool: list[str], rng: random.Random, idx: int, split: str) -> ReasoningExample:
    n = 2 if family == "pairwise_numeric" else rng.choice(FAMILY_N_ENTITIES["numeric_multi"])
    entities = _sample_distinct(split_pool, n, rng)
    lo, hi = pb.DOMAINS[domain].value_range
    values = [rng.randint(lo, hi) for _ in entities]

    force_tie = rng.random() < TIE_PROBABILITY
    if force_tie:
        values[1] = values[0]  # tie is always between indices (0, 1) -- see _choose_numeric_question

    question_kind, target = _choose_numeric_question(n, force_tie, rng)
    prompt = pb.render_numeric_prompt(domain, entities, values, question_kind, target, rng)
    answer = derive_ground_truth(entities, values, question_kind, pb.TIE_WORD, target)
    return ReasoningExample(
        id=f"{pb.LANG_PREFIX}_{family}_{domain}_{idx:06d}", template_family=family, domain=domain,
        n_entities=n, entities=entities, values=[float(v) for v in values], unit=pb.DOMAINS[domain].unit,
        question_kind=question_kind, target=list(target) if target else None,
        prompt=prompt, answer=answer, split=split,
    )


def generate_dataset(pb: ModuleType, seed: int, target_size: int) -> dict[str, list[ReasoningExample]]:
    """
    Purpose: Generate the full train/val/test synthetic reasoning dataset
        for one language's phrasebank module.
    Parameters:
        pb: A phrasebank module (phrasebank_hindi or phrasebank_nepali)
            exposing LANG_PREFIX, DOMAINS, ENTITY_POOLS (already partitioned
            by partition_pool()), TIE_WORD, render_ordering_prompt,
            render_numeric_prompt.
        seed: RNG seed for example generation (entity-pool partitioning uses
            its own fixed seed inside the phrasebank module, independent of this).
        target_size: Approximate total example count across all three
            splits (see module docstring for the 70/15/15 + holdout split).
    Return: {"train": [...], "val": [...], "test": [...]} of ReasoningExample.
    """
    rng = random.Random(seed)
    domains = list(pb.DOMAINS.keys())
    shared_families = [f for f in ALL_FAMILIES if f != CHAIN_5HOP_HOLDOUT_FAMILY]

    splits: dict[str, list[ReasoningExample]] = {"train": [], "val": [], "test": []}
    seen_prompts: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    counters: dict[tuple[str, str], int] = {}

    def next_idx(family: str, domain: str) -> int:
        key = (family, domain)
        counters[key] = counters.get(key, 0) + 1
        return counters[key]

    def make_one(split: str, family: str) -> ReasoningExample:
        domain = rng.choice(domains)
        entity_kind = pb.DOMAINS[domain].entity_kind
        split_pool = pb.ENTITY_POOLS[entity_kind][split]
        idx = next_idx(family, domain)
        if family == "pairwise_symbolic":
            return _gen_pairwise_symbolic(pb, domain, split_pool, rng, idx, split)
        if family in ("transitive_3", "chain_4hop", "chain_5hop"):
            return _gen_ordering_chain(pb, family, domain, split_pool, rng, idx, split)
        return _gen_numeric(pb, family, domain, split_pool, rng, idx, split)

    def fill_split(split: str, families: list[str], count: int) -> None:
        """Add `count` more examples to splits[split] (incremental, not an
        absolute target length) -- so a second call on the same split (the
        structural-holdout pass below) genuinely adds to what's already there
        instead of being a no-op once the split already has >= count items."""
        target_len = len(splits[split]) + count
        attempts = 0
        max_attempts = count * 20 + 100  # generous retry budget for exact-duplicate collisions
        while len(splits[split]) < target_len and attempts < max_attempts:
            attempts += 1
            family = rng.choice(families)
            example = make_one(split, family)
            if example.prompt in seen_prompts[split]:
                continue  # collision within this split -- re-roll, don't fail generation over it
            seen_prompts[split].add(example.prompt)
            splits[split].append(example)

    for split in SPLITS:
        fill_split(split, shared_families, round(target_size * SPLIT_FRACTIONS[split]))

    # Structural holdout: chain_5hop generated for test only.
    fill_split("test", [CHAIN_5HOP_HOLDOUT_FAMILY], round(target_size * HOLDOUT_FRACTION_OF_TARGET))

    for split in SPLITS:
        rng.shuffle(splits[split])

    return splits


def check_no_leakage(splits: dict[str, list[ReasoningExample]], pb: ModuleType) -> LeakageReport:
    """
    Purpose: Hard, evidence-backed verification of the three leakage
        guarantees the dataset design promises (see module docstring) --
        NOT a soft convention. Called inline right after generation (see
        generate.py) and re-runnable standalone against committed JSONL
        (see check_no_leakage.py) without regenerating anything.
    Parameters:
        splits: {"train": [...], "val": [...], "test": [...]} of ReasoningExample.
        pb: The phrasebank module the dataset was generated from (supplies ENTITY_POOLS for cross-check).
    Return: LeakageReport with pass/fail + the actual overlap counts for each check.
    """
    entity_overlap: dict[str, int] = {}
    entity_ok = True
    for entity_kind, pools in pb.ENTITY_POOLS.items():
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = set(pools[a]) & set(pools[b])
            entity_overlap[f"{entity_kind}:{a}-{b}"] = len(overlap)
            if overlap:
                entity_ok = False
    # Also directly check the entities actually used in each split never cross a boundary
    # (belt-and-suspenders against a generator bug drawing from the wrong split's pool).
    used_entities = {split: {e for ex in examples for e in ex.entities} for split, examples in splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = used_entities[a] & used_entities[b]
        entity_overlap[f"used:{a}-{b}"] = len(overlap)
        if overlap:
            entity_ok = False

    prompt_overlap: dict[str, int] = {}
    prompt_ok = True
    prompt_sets = {split: {ex.prompt for ex in examples} for split, examples in splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = prompt_sets[a] & prompt_sets[b]
        prompt_overlap[f"{a}-{b}"] = len(overlap)
        if overlap:
            prompt_ok = False

    holdout_families_train = {ex.template_family for ex in splits["train"]}
    holdout_families_val = {ex.template_family for ex in splits["val"]}
    holdout_in_test = any(ex.template_family == CHAIN_5HOP_HOLDOUT_FAMILY for ex in splits["test"])
    structural_ok = (
        CHAIN_5HOP_HOLDOUT_FAMILY not in holdout_families_train
        and CHAIN_5HOP_HOLDOUT_FAMILY not in holdout_families_val
        and holdout_in_test
    )

    return LeakageReport(
        entity_partition_ok=entity_ok, entity_overlap_counts=entity_overlap,
        exact_prompt_dedup_ok=prompt_ok, exact_prompt_overlap_counts=prompt_overlap,
        structural_holdout_ok=structural_ok, holdout_family=CHAIN_5HOP_HOLDOUT_FAMILY,
    )


def write_splits(out_dir: Path, splits: dict[str, list[ReasoningExample]]) -> None:
    """
    Purpose: Write each split to <out_dir>/<split>.jsonl, one ReasoningExample per line.
    Parameters:
        out_dir: Destination directory (created if needed).
        splits: {"train": [...], "val": [...], "test": [...]}.
    Return: None.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, examples in splits.items():
        path = out_dir / f"{split}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(asdict(ex), ensure_ascii=False) + "\n")


def write_generation_stats(stats_path: Path, lang: str, splits: dict[str, list[ReasoningExample]], leakage: LeakageReport, seed: int, target_size: int) -> None:
    """
    Purpose: Write generation_stats.json -- the source of truth the report's
        dataset table and leakage subsection read from, never hand-typed.
    Parameters:
        stats_path: Destination generation_stats.json path.
        lang: "hindi" or "nepali".
        splits: The generated dataset.
        leakage: Result of check_no_leakage() on this same dataset.
        seed, target_size: Generation parameters, for reproducibility.
    Return: None.
    """
    per_split = {}
    for split, examples in splits.items():
        by_family: dict[str, int] = {}
        by_domain: dict[str, int] = {}
        for ex in examples:
            by_family[ex.template_family] = by_family.get(ex.template_family, 0) + 1
            by_domain[ex.domain] = by_domain.get(ex.domain, 0) + 1
        per_split[split] = {"n_examples": len(examples), "by_template_family": by_family, "by_domain": by_domain}

    payload = {
        "lang": lang,
        "seed": seed,
        "target_size": target_size,
        "splits": per_split,
        "leakage_report": {
            "all_ok": leakage.all_ok,
            "entity_partition_ok": leakage.entity_partition_ok,
            "entity_overlap_counts": leakage.entity_overlap_counts,
            "exact_prompt_dedup_ok": leakage.exact_prompt_dedup_ok,
            "exact_prompt_overlap_counts": leakage.exact_prompt_overlap_counts,
            "structural_holdout_ok": leakage.structural_holdout_ok,
            "holdout_family": leakage.holdout_family,
        },
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
