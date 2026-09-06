"""
phrasebank_nepali.py (scripts.processing.synthetic)

Purpose: Nepali's vocabulary and sentence-rendering functions for the Phase
3 synthetic reasoning dataset -- mirrors phrasebank_hindi.py's structure
exactly (same six domains, same template-family logic delegated to
generate_reasoning.py) but with fully independent Nepali vocabulary and
entity-name pools, never derived from or shared with the Hindi phrasebank.
Same grammar-safety choice as Hindi: one regular, well-known construction --
the "than" postposition भन्दा plus a direct comparative adjective ("X, Y
भन्दा ठूलो छ" = "X is older than Y") -- rather than idiomatic variety that
risks subtly wrong Nepali. This file should be read end-to-end by a
fluent/native Nepali speaker before the real finetuning run launches (see
the Phase 3 plan's stop-and-report checkpoint) -- I am not a certified
native speaker and treat that review as a required step, not a formality.

Usage:
    import scripts.processing.synthetic.phrasebank_nepali as pb
    from scripts.processing.synthetic.generate_reasoning import generate_dataset
    splits = generate_dataset(pb, seed=1337, target_size=18000)
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import random

from scripts.processing.synthetic.generate_reasoning import DomainWords, partition_pool, to_devanagari_digits

LANG_PREFIX = "ne"
TIE_WORD = "हो"
ANSWER_PREFIX = "उत्तर:"

# --- Entity-name pools -------------------------------------------------
# Partitioned into disjoint train/val/test subsets at import time (fixed
# seed, independent of the example-generation seed and of Hindi's pools --
# see generate_reasoning.py's module docstring). Person names, chosen from
# common Nepali given names, naturally overlap somewhat with Hindi's pool
# (shared North-Indian/Nepali Hindu naming conventions) -- that's incidental
# and expected, not a violation of "no shared data": each language's
# dataset files, generation, and partitioning are fully independent
# artifacts regardless of surface-level name overlap.

_PERSON_NAMES = [
    "राम", "श्याम", "मोहन", "सोहन", "गीता", "सीता", "हरि", "गोपाल", "विष्णु", "कृष्ण",
    "सुनिता", "कमला", "विमला", "सरिता", "अनिता", "विनोद", "प्रकाश", "दिपक", "सन्तोष", "विकास",
    "राजु", "सुरज", "विजय", "अर्जुन", "नबिन", "सागर", "समिर", "प्रविण", "निर्मल", "राजेश",
    "सुशिल", "विशाल", "सुजन", "प्रदिप", "गणेश", "शिव", "दुर्गा", "लक्ष्मी", "पार्वती", "सरस्वती",
    "बिनिता", "सुनिल", "अनिल", "दिनेश", "महेश", "रमेश", "नविन", "किरण", "पूजा", "सपना",
    "रेखा", "माया", "कल्पना", "इन्दिरा", "रोशनी", "अनुप", "प्रेम", "तुलसी", "बहादुर", "कान्छा",
]

_ITEM_NAMES = [
    "सुन्तला", "केरा", "स्याउ", "किताब", "कलम", "घडी", "साइकल", "मोबाइल", "टोपी", "जुत्ता",
    "झोला", "छाता", "कुर्सी", "टेबल", "पंखा", "बत्ती", "बोरा", "भाँडा", "खेलौना", "चश्मा",
    "कप", "प्लेट", "चम्चा", "बाल्टी", "कम्बल", "तकिया", "बोतल", "डोरी", "झुम्का", "माला",
]  # 30 total -- kept well above the max 5 distinct entities any single family needs, even after the train/val/test partition (see partition_pool)

_PLACE_NAMES = [
    "काठमाडौं", "पोखरा", "विराटनगर", "धरान", "बुटवल", "नेपालगंज", "इटहरी", "जनकपुर", "हेटौंडा", "दमक",
    "भरतपुर", "लाहान", "गोरखा", "पाटन", "भक्तपुर", "इलाम", "तानसेन", "सुर्खेत", "जुम्ला", "ताप्लेजुङ",
    "वीरगंज", "दमौली", "तुलसीपुर", "घोराही", "लमजुङ", "स्याङ्जा", "बाग्लुङ", "पर्वत", "रामेछाप", "संखुवासभा",
]  # 30 total -- see _ITEM_NAMES comment

_POOL_PARTITION_SEED = 9191  # independent of Hindi's partition seed and of the example-generation seed

ENTITY_POOLS = {
    "person": partition_pool(_PERSON_NAMES, seed=_POOL_PARTITION_SEED),
    "item": partition_pool(_ITEM_NAMES, seed=_POOL_PARTITION_SEED + 1),
    "place": partition_pool(_PLACE_NAMES, seed=_POOL_PARTITION_SEED + 2),
}

# --- Domains -------------------------------------------------------------

DOMAINS: dict[str, DomainWords] = {
    "age": DomainWords(entity_kind="person", unit="वर्ष", value_range=(18, 70)),
    "height": DomainWords(entity_kind="person", unit="सेन्टिमिटर", value_range=(140, 195)),
    "weight": DomainWords(entity_kind="person", unit="किलो", value_range=(40, 100)),
    "speed": DomainWords(entity_kind="person", unit="किमी प्रति घण्टा", value_range=(5, 120)),
    "price": DomainWords(entity_kind="item", unit="रुपैयाँ", value_range=(10, 5000)),
    "distance": DomainWords(entity_kind="place", unit="किलोमिटर", value_range=(1, 2000)),
}

ADJ_MORE = {"age": "ठूलो", "height": "अग्लो", "weight": "गह्रौं", "speed": "छिटो", "price": "महँगो", "distance": "टाढा"}
ATTR_NOUN = {"age": "उमेर", "height": "उचाइ", "weight": "तौल", "speed": "गति", "price": "मूल्य", "distance": "दूरी"}

# --- Symbolic (no explicit numeric value) rendering -----------------------

_ORDER_STATEMENT_TEMPLATES = [
    lambda a, b, adj: f"{a}, {b} भन्दा {adj} छ।",
    lambda a, b, adj: f"{b} को तुलनामा {a} बढी {adj} छ।",
    lambda a, b, adj: f"{a} र {b} मध्ये, {a} बढी {adj} छ।",
]

_MAX_QUESTION_TEMPLATES = [
    lambda adj: f"यी मध्ये सबैभन्दा {adj} को हो?",
    lambda adj: f"यी सबैमा सबैभन्दा {adj} को हो?",
    lambda adj: f"सबैभन्दा {adj} को हो?",
]

_MIN_QUESTION_TEMPLATES = [
    lambda adj: f"यी मध्ये सबैभन्दा कम {adj} को हो?",
    lambda adj: f"यी सबैमा सबैभन्दा कम {adj} को हो?",
    lambda adj: f"सबैभन्दा कम {adj} को हो?",
]

_MID_QUESTION_TEMPLATES = [
    lambda: "यी मध्ये बीचमा को पर्छ?",
    lambda: "तीन जनामध्ये बीचको को हो?",
]

_PAIRWISE_ORDER_QUESTION_TEMPLATES = [
    lambda x, y, adj: f"{x} र {y} मध्ये को बढी {adj} छ?",
    lambda x, y, adj: f"{x} र {y} मा, को बढी {adj} छ?",
    lambda x, y, adj: f"यी दुई मध्ये -- {x} वा {y} -- को बढी {adj} छ?",
]


def render_ordering_prompt(domain: str, entities: list[str], question_kind: str, target: tuple[int, int] | None, rng: random.Random) -> str:
    """
    Purpose: Nepali counterpart of phrasebank_hindi.render_ordering_prompt --
        see that module's docstring for the full contract (identical
        interface, independent vocabulary).
    """
    adj = ADJ_MORE[domain]
    clauses = [rng.choice(_ORDER_STATEMENT_TEMPLATES)(entities[i], entities[i + 1], adj) for i in range(len(entities) - 1)]
    rng.shuffle(clauses)
    statement = " ".join(clauses)

    if question_kind == "max":
        question = rng.choice(_MAX_QUESTION_TEMPLATES)(adj)
    elif question_kind == "min":
        question = rng.choice(_MIN_QUESTION_TEMPLATES)(adj)
    elif question_kind == "mid":
        question = rng.choice(_MID_QUESTION_TEMPLATES)()
    elif question_kind == "pairwise":
        assert target is not None
        x, y = entities[target[0]], entities[target[1]]
        question = rng.choice(_PAIRWISE_ORDER_QUESTION_TEMPLATES)(x, y, adj)
    else:
        raise ValueError(f"unsupported question_kind for ordering prompt: {question_kind!r}")

    return f"{statement} {question} {ANSWER_PREFIX}"


# --- Numeric (explicit values, possible ties) rendering --------------------

_NUMERIC_STATEMENT_TEMPLATE = lambda name, noun, value, unit: f"{name} को {noun} {to_devanagari_digits(value)} {unit} छ।"

_NUMERIC_MAX_QUESTION_TEMPLATES = [
    lambda noun: f"यी मध्ये कसको {noun} सबैभन्दा बढी छ?",
    lambda noun: f"कसको {noun} बढी छ?",
    lambda noun: f"यी सबैमा कसको {noun} बढी छ?",
]

_NUMERIC_MIN_QUESTION_TEMPLATES = [
    lambda noun: f"यी मध्ये कसको {noun} सबैभन्दा कम छ?",
    lambda noun: f"कसको {noun} कम छ?",
    lambda noun: f"यी सबैमा कसको {noun} सबैभन्दा कम छ?",
]

_NUMERIC_PAIRWISE_QUESTION_TEMPLATES = [
    lambda x, y, noun: f"{x} र {y} मध्ये कसको {noun} बढी छ?",
    lambda x, y, noun: f"{x} र {y} मा, कसको {noun} बढी छ?",
]

_NUMERIC_EQUAL_QUESTION_TEMPLATES = [
    lambda x, y, noun: f"के {x} र {y} को {noun} बराबर छ?",
    lambda x, y, noun: f"के {x} र {y} को {noun} उस्तै छ?",
]


def render_numeric_prompt(domain: str, entities: list[str], values: list[int], question_kind: str, target: tuple[int, int] | None, rng: random.Random) -> str:
    """
    Purpose: Nepali counterpart of phrasebank_hindi.render_numeric_prompt --
        see that module's docstring for the full contract (identical
        interface, independent vocabulary).
    """
    noun = ATTR_NOUN[domain]
    unit = DOMAINS[domain].unit
    clauses = [_NUMERIC_STATEMENT_TEMPLATE(name, noun, value, unit) for name, value in zip(entities, values)]
    rng.shuffle(clauses)
    statement = " ".join(clauses)

    if question_kind == "max":
        question = rng.choice(_NUMERIC_MAX_QUESTION_TEMPLATES)(noun)
    elif question_kind == "min":
        question = rng.choice(_NUMERIC_MIN_QUESTION_TEMPLATES)(noun)
    elif question_kind == "pairwise":
        assert target is not None
        x, y = entities[target[0]], entities[target[1]]
        question = rng.choice(_NUMERIC_PAIRWISE_QUESTION_TEMPLATES)(x, y, noun)
    elif question_kind == "equal":
        assert target is not None
        x, y = entities[target[0]], entities[target[1]]
        question = rng.choice(_NUMERIC_EQUAL_QUESTION_TEMPLATES)(x, y, noun)
    else:
        raise ValueError(f"unsupported question_kind for numeric prompt: {question_kind!r}")

    return f"{statement} {question} {ANSWER_PREFIX}"
