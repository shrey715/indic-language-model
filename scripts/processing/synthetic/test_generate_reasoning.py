"""
test_generate_reasoning.py (scripts.processing.synthetic)

Purpose: Tests for the synthetic reasoning dataset generator -- ground-truth
correctness (recomputed independently from each example's own relation
data), the three leakage guarantees (both directions: pass on a correctly
generated dataset, fail on a deliberately corrupted one), and generation
determinism. Runs against both real phrasebank modules (not a mock
phrasebank) with a small target_size for speed.

Usage:
    uv run pytest scripts/processing/synthetic/test_generate_reasoning.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import copy

import pytest

import scripts.processing.synthetic.phrasebank_hindi as pb_hindi
import scripts.processing.synthetic.phrasebank_nepali as pb_nepali
from scripts.processing.synthetic.generate_reasoning import (
    ALL_FAMILIES,
    CHAIN_5HOP_HOLDOUT_FAMILY,
    ReasoningExample,
    check_no_leakage,
    derive_ground_truth,
    generate_dataset,
    partition_pool,
    to_devanagari_digits,
)

PHRASEBANKS = [pb_hindi, pb_nepali]
SMALL_TARGET_SIZE = 400  # enough to exercise every family/domain at least a few times, small enough to run fast


@pytest.mark.parametrize("pb", PHRASEBANKS, ids=["hindi", "nepali"])
def test_ground_truth_matches_relation_spec(pb):
    """Recompute every generated example's answer independently, from its
    own stored (entities, values, question_kind, target), and assert it
    matches the stored `answer` -- catches any drift between render_*_prompt
    (which renders the question text) and derive_ground_truth (which
    derives the answer), since both must agree on the same question_kind/target."""
    splits = generate_dataset(pb, seed=7, target_size=SMALL_TARGET_SIZE)
    checked = 0
    for examples in splits.values():
        for ex in examples:
            target = tuple(ex.target) if ex.target is not None else None
            recomputed = derive_ground_truth(ex.entities, ex.values, ex.question_kind, pb.TIE_WORD, target)
            assert recomputed == ex.answer, f"{ex.id}: recomputed {recomputed!r} != stored {ex.answer!r}"
            checked += 1
    assert checked > 0


@pytest.mark.parametrize("pb", PHRASEBANKS, ids=["hindi", "nepali"])
def test_derive_ground_truth_symbolic_max_min_mid(pb):
    entities = ["A", "B", "C"]  # A most ADJ ... C least ADJ, by definition of order
    assert derive_ground_truth(entities, None, "max", pb.TIE_WORD) == "A"
    assert derive_ground_truth(entities, None, "min", pb.TIE_WORD) == "C"
    assert derive_ground_truth(entities, None, "mid", pb.TIE_WORD) == "B"
    assert derive_ground_truth(entities, None, "pairwise", pb.TIE_WORD, target=(0, 2)) == "A"
    assert derive_ground_truth(entities, None, "pairwise", pb.TIE_WORD, target=(2, 0)) == "A"


@pytest.mark.parametrize("pb", PHRASEBANKS, ids=["hindi", "nepali"])
def test_derive_ground_truth_numeric(pb):
    entities = ["A", "B", "C"]
    values = [30, 50, 10]
    assert derive_ground_truth(entities, values, "max", pb.TIE_WORD) == "B"
    assert derive_ground_truth(entities, values, "min", pb.TIE_WORD) == "C"
    assert derive_ground_truth(entities, values, "pairwise", pb.TIE_WORD, target=(0, 2)) == "A"
    assert derive_ground_truth(entities, values, "equal", pb.TIE_WORD, target=(0, 1)) == pb.TIE_WORD


@pytest.mark.parametrize("pb", PHRASEBANKS, ids=["hindi", "nepali"])
def test_entity_pools_are_large_enough_for_generalization(pb):
    """Small pools make it easy for the model to memorize name-pair
    statistics instead of learning the comparison operation itself -- keep
    each pool large enough that even after the train/val/test partition,
    train still sees a wide variety of distinct entities (see report/phase3's
    discussion of weak structural generalization on the held-out chain-5-hop
    family, plausibly worsened by the original ~36-name effective train pool)."""
    assert len(pb.ENTITY_POOLS["person"]["train"]) >= 100
    assert len(pb.ENTITY_POOLS["item"]["train"]) >= 40
    assert len(pb.ENTITY_POOLS["place"]["train"]) >= 40


@pytest.mark.parametrize("pb", PHRASEBANKS, ids=["hindi", "nepali"])
def test_entity_pool_partition_is_disjoint(pb):
    for entity_kind, pools in pb.ENTITY_POOLS.items():
        train, val, test = set(pools["train"]), set(pools["val"]), set(pools["test"])
        assert not (train & val), f"{entity_kind}: train/val overlap"
        assert not (train & test), f"{entity_kind}: train/test overlap"
        assert not (val & test), f"{entity_kind}: val/test overlap"
        # every name in the original pool is accounted for exactly once
        assert len(train) + len(val) + len(test) == len(train | val | test)


def test_to_devanagari_digits():
    assert to_devanagari_digits(0) == "०"
    assert to_devanagari_digits(7) == "७"
    assert to_devanagari_digits(1887) == "१८८७"
    assert to_devanagari_digits(1530) == "१५३०"


@pytest.mark.parametrize("pb", PHRASEBANKS, ids=["hindi", "nepali"])
def test_numeric_prompts_use_devanagari_not_arabic_digits(pb):
    """Numeric statement text must render values in Devanagari numerals --
    the pretraining corpus's actual convention (confirmed by inspecting the
    trained tokenizer vocab: real merged BPE tokens exist for Devanagari
    digit sequences, none for Arabic ones) -- not Arabic numerals, which
    would hand the model tokens it never saw during pretraining."""
    splits = generate_dataset(pb, seed=41, target_size=SMALL_TARGET_SIZE)
    checked = 0
    for examples in splits.values():
        for ex in examples:
            if ex.values is None:
                continue
            assert not any(c in "0123456789" for c in ex.prompt), f"{ex.id}: prompt contains an Arabic digit: {ex.prompt!r}"
            checked += 1
    assert checked > 0


def test_partition_pool_is_deterministic():
    names = [f"name_{i}" for i in range(30)]
    a = partition_pool(names, seed=123)
    b = partition_pool(names, seed=123)
    assert a == b


@pytest.mark.parametrize("pb", PHRASEBANKS, ids=["hindi", "nepali"])
def test_leakage_check_passes_on_correctly_generated_dataset(pb):
    splits = generate_dataset(pb, seed=11, target_size=SMALL_TARGET_SIZE)
    report = check_no_leakage(splits, pb)
    assert report.entity_partition_ok, report.entity_overlap_counts
    assert report.exact_prompt_dedup_ok, report.exact_prompt_overlap_counts
    assert report.structural_holdout_ok
    assert report.all_ok


@pytest.mark.parametrize("pb", PHRASEBANKS, ids=["hindi", "nepali"])
def test_leakage_check_catches_entity_overlap(pb):
    """Deliberately corrupt one train example to reuse a val-only entity name, and assert the check catches it."""
    splits = generate_dataset(pb, seed=13, target_size=SMALL_TARGET_SIZE)
    corrupted = copy.deepcopy(splits)
    val_only_name = corrupted["val"][0].entities[0]
    corrupted["train"][0] = ReasoningExample(**{**corrupted["train"][0].__dict__, "entities": [val_only_name, val_only_name + "_x"]})
    report = check_no_leakage(corrupted, pb)
    assert not report.entity_partition_ok
    assert not report.all_ok


@pytest.mark.parametrize("pb", PHRASEBANKS, ids=["hindi", "nepali"])
def test_leakage_check_catches_exact_prompt_duplicate(pb):
    """Deliberately duplicate a train prompt into test, and assert the check catches it."""
    splits = generate_dataset(pb, seed=17, target_size=SMALL_TARGET_SIZE)
    corrupted = copy.deepcopy(splits)
    duplicated = ReasoningExample(**{**corrupted["train"][0].__dict__, "split": "test"})
    corrupted["test"].append(duplicated)
    report = check_no_leakage(corrupted, pb)
    assert not report.exact_prompt_dedup_ok
    assert not report.all_ok


@pytest.mark.parametrize("pb", PHRASEBANKS, ids=["hindi", "nepali"])
def test_leakage_check_catches_structural_holdout_violation(pb):
    """Deliberately leak a chain_5hop example into train, and assert the check catches it."""
    splits = generate_dataset(pb, seed=19, target_size=SMALL_TARGET_SIZE)
    corrupted = copy.deepcopy(splits)
    test_chain5 = next(ex for ex in corrupted["test"] if ex.template_family == CHAIN_5HOP_HOLDOUT_FAMILY)
    corrupted["train"].append(ReasoningExample(**{**test_chain5.__dict__, "split": "train"}))
    report = check_no_leakage(corrupted, pb)
    assert not report.structural_holdout_ok
    assert not report.all_ok


@pytest.mark.parametrize("pb", PHRASEBANKS, ids=["hindi", "nepali"])
def test_chain_5hop_only_in_test(pb):
    splits = generate_dataset(pb, seed=23, target_size=SMALL_TARGET_SIZE)
    assert not any(ex.template_family == CHAIN_5HOP_HOLDOUT_FAMILY for ex in splits["train"])
    assert not any(ex.template_family == CHAIN_5HOP_HOLDOUT_FAMILY for ex in splits["val"])
    assert any(ex.template_family == CHAIN_5HOP_HOLDOUT_FAMILY for ex in splits["test"])


@pytest.mark.parametrize("pb", PHRASEBANKS, ids=["hindi", "nepali"])
def test_shared_families_represented_in_every_split(pb):
    shared_families = [f for f in ALL_FAMILIES if f != CHAIN_5HOP_HOLDOUT_FAMILY]
    splits = generate_dataset(pb, seed=29, target_size=SMALL_TARGET_SIZE)
    for split, examples in splits.items():
        families_present = {ex.template_family for ex in examples}
        for family in shared_families:
            assert family in families_present, f"{split} missing family {family}"


@pytest.mark.parametrize("pb", PHRASEBANKS, ids=["hindi", "nepali"])
def test_generation_is_deterministic_given_seed(pb):
    a = generate_dataset(pb, seed=42, target_size=SMALL_TARGET_SIZE)
    b = generate_dataset(pb, seed=42, target_size=SMALL_TARGET_SIZE)
    for split in ("train", "val", "test"):
        assert [ex.prompt for ex in a[split]] == [ex.prompt for ex in b[split]]
        assert [ex.answer for ex in a[split]] == [ex.answer for ex in b[split]]


@pytest.mark.parametrize("pb", PHRASEBANKS, ids=["hindi", "nepali"])
def test_answers_are_always_entity_names_or_tie_word(pb):
    """No numeric-delta answers -- see the schema note in the Phase 3 plan
    about avoiding Devanagari-numeral normalization in the eval scorer."""
    splits = generate_dataset(pb, seed=31, target_size=SMALL_TARGET_SIZE)
    for examples in splits.values():
        for ex in examples:
            assert ex.answer == pb.TIE_WORD or ex.answer in ex.entities
