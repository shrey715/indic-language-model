"""
phrasebank_hindi.py (scripts.processing.synthetic)

Purpose: Hindi's vocabulary and sentence-rendering functions for the Phase 3
synthetic reasoning dataset -- entity-name pools, per-domain comparative
adjectives/attribute nouns, and the two render_*_prompt functions
generate_reasoning.py calls to turn a (domain, entities, values,
question_kind, target) relation spec into natural Hindi text. All grammar
here uses one deliberately narrow, regular construction -- the "than"
postposition से plus a direct comparative adjective ("X, Y से बड़ा है" = "X is
older than Y") -- chosen because it's a small, well-known pattern that's
easy to get right and easy to review, rather than reaching for idiomatic
variety that risks subtly wrong Hindi. This file should be read end-to-end
by a fluent/native Hindi speaker before the real finetuning run launches
(see the Phase 3 plan's stop-and-report checkpoint) -- I am not a certified
native speaker and treat that review as a required step, not a formality.

Six attribute domains, all sharing the same "X, Y से ADJ है" statement
skeleton so the grammar pattern only needs reviewing once: age, height,
weight, speed (all over named people), price (over named items), distance
(over named places). Two domains that don't fit this clean copula-adjective
pattern (quantity, duration -- both need a "has more Xs" / "takes longer"
verb construction, a structurally different and higher-risk sentence type)
were deliberately left out rather than forced in.

Usage:
    import scripts.processing.synthetic.phrasebank_hindi as pb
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

LANG_PREFIX = "hi"
TIE_WORD = "हाँ"
ANSWER_PREFIX = "उत्तर:"

# --- Entity-name pools -------------------------------------------------
# Partitioned into disjoint train/val/test subsets at import time (fixed
# seed, independent of the example-generation seed) -- the primary leakage
# guard, see generate_reasoning.py's module docstring.

_PERSON_NAMES = [
    "राम", "श्याम", "मोहन", "सोहन", "गीता", "सीता", "रीता", "मीरा", "अजय", "विजय",
    "संजय", "रोहन", "कुणाल", "अमित", "सुमित", "राहुल", "नेहा", "पूजा", "प्रिया", "अंजलि",
    "दीपक", "राजेश", "सुरेश", "महेश", "रमेश", "आरती", "कविता", "सुनीता", "ममता", "ऊषा",
    "विकास", "विनोद", "प्रवीण", "संदीप", "अनिल", "सुनील", "वीरेंद्र", "हरीश", "गिरीश", "नरेश",
    "दिनेश", "यश", "आर्यन", "ईशान", "कार्तिक", "अभिषेक", "निखिल", "वरुण", "तनुज", "कुसुम",
    "रचना", "स्वाति", "पल्लवी", "नमिता", "ज्योति", "शोभा", "सरिता", "मनीषा", "रेखा", "इंदु",
    # -- expanded (Phase 3 refinement): the original 60-name pool left only ~36
    # names in the train split after partition_pool's 60/20/20 split, letting
    # the model plausibly memorize name-pair statistics instead of learning
    # the comparison operation -- see report/phase3's discussion of weak
    # structural generalization on the held-out chain-5-hop family.
    "अनुज", "तरुण", "हर्ष", "मयंक", "गौरव", "सौरभ", "प्रतीक", "अंकित", "पंकज", "राजीव",
    "संजीव", "अशोक", "विनय", "प्रकाश", "सत्यम", "धीरज", "बलराम", "केशव", "गोपाल", "माधव",
    "नंदन", "तुषार", "आकाश", "आदित्य", "अभिनव", "रजत", "विपुल", "हिमांशु", "शशांक", "अनुराग",
    "प्रणव", "रोहित", "मनोज", "जयंत", "प्रमोद", "सुधीर", "राकेश", "यशवंत", "हेमंत", "अरुण",
    "सुभाष", "भूपेंद्र", "धर्मेंद्र", "जितेंद्र", "नरेंद्र", "महेंद्र", "सुरेंद्र", "बृजेश", "राजकुमार", "ओम",
    "कमलेश", "उमेश", "दिलीप", "अनूप", "समीर", "कपिल", "ऋषभ", "अर्पित", "देवेंद्र", "राजन",
    "सुमन", "अनु", "नीलम", "प्रीति", "शिखा", "सोनम", "दीपिका", "नंदिनी", "वंदना", "शालिनी",
    "अर्चना", "वर्षा", "गार्गी", "भावना", "चंचल", "दीक्षा", "ऋतु", "गायत्री", "यामिनी", "तनुजा",
    "वैशाली", "मंजू", "सरोज", "कल्पना", "विद्या", "राधिका", "अनुपमा", "सुधा", "कमला", "विमला",
    "प्रेमा", "सुलोचना", "हेमा", "बबीता", "संगीता", "ललिता", "निर्मला", "शांति", "कुमुद", "यशोदा",
    "मृदुला", "अंबिका", "चित्रा", "दिव्या", "ऐश्वर्या", "श्रुति", "स्नेहा", "पायल", "रिया", "काव्या",
    "अनन्या", "इशिता", "मानसी", "सिमरन", "तान्या", "नव्या", "अवनी", "भारती", "उर्मिला", "सुजाता",
]

_ITEM_NAMES = [
    "आम", "केला", "सेब", "किताब", "कलम", "घड़ी", "साइकिल", "मोबाइल", "टोपी", "जूता",
    "बैग", "छाता", "कुर्सी", "मेज़", "पंखा", "लैंप", "थैला", "बर्तन", "खिलौना", "चश्मा",
    "अनार", "नारियल", "अंगूर", "तरबूज़", "बाल्टी", "तकिया", "कंबल", "चादर", "बोतल", "डोरी",
    # -- expanded (Phase 3 refinement, see _PERSON_NAMES comment above)
    "पेंसिल", "रबड़", "स्केल", "डायरी", "अलमारी", "झूला", "पालना", "दर्पण", "कंघी", "साबुन",
    "तौलिया", "चप्पल", "सैंडल", "दस्ताने", "मोज़े", "स्वेटर", "शॉल", "रुमाल", "अंगूठी", "हार",
    "कंगन", "झुमका", "चूड़ी", "बटुआ", "पर्स", "चाबी", "ताला", "सीढ़ी", "झाड़ू", "चिमटा",
    "तवा", "कड़ाही", "चम्मच", "कांटा", "छुरी", "गिलास", "थाली", "कटोरी", "जग", "फूलदान",
    "गमला", "टोकरी", "रस्सी", "सीटी", "पतंग",
]  # 75 total -- kept well above the max 5 distinct entities any single family needs, even after the train/val/test partition (see partition_pool)

_PLACE_NAMES = [
    "दिल्ली", "मुंबई", "जयपुर", "लखनऊ", "पटना", "आगरा", "वाराणसी", "इंदौर", "भोपाल", "नागपुर",
    "सूरत", "कानपुर", "चेन्नई", "पुणे", "अहमदाबाद", "कोलकाता", "राँची", "गुवाहाटी", "शिमला", "जोधपुर",
    "नोएडा", "गाज़ियाबाद", "वडोदरा", "कोच्चि", "अमृतसर", "देहरादून", "उदयपुर", "मैसूर", "नासिक", "रायपुर",
    # -- expanded (Phase 3 refinement, see _PERSON_NAMES comment above)
    "भुवनेश्वर", "चंडीगढ़", "फ़रीदाबाद", "गुड़गांव", "विशाखापत्तनम", "विजयवाड़ा", "तिरुवनंतपुरम", "कोझिकोड", "मदुरै", "कोयंबटूर",
    "सलेम", "तिरुचिरापल्ली", "गया", "मुजफ्फरपुर", "दरभंगा", "इलाहाबाद", "मेरठ", "अलीगढ़", "बरेली", "मुरादाबाद",
    "ग्वालियर", "जबलपुर", "उज्जैन", "सागर", "रतलाम", "अजमेर", "बीकानेर", "कोटा", "जैसलमेर", "भरतपुर",
    "राजकोट", "भावनगर", "जामनगर", "आणंद", "नवसारी", "धनबाद", "जमशेदपुर", "बोकारो", "सिलीगुड़ी", "दुर्गापुर",
    "आसनसोल", "रायगढ़", "बिलासपुर", "कोरबा", "शिलांग",
]  # 75 total -- see _ITEM_NAMES comment

_POOL_PARTITION_SEED = 4242  # independent of example-generation seed; fixed so partitions are stable across runs

ENTITY_POOLS = {
    "person": partition_pool(_PERSON_NAMES, seed=_POOL_PARTITION_SEED),
    "item": partition_pool(_ITEM_NAMES, seed=_POOL_PARTITION_SEED + 1),
    "place": partition_pool(_PLACE_NAMES, seed=_POOL_PARTITION_SEED + 2),
}

# --- Domains -------------------------------------------------------------

DOMAINS: dict[str, DomainWords] = {
    "age": DomainWords(entity_kind="person", unit="साल", value_range=(18, 70)),
    "height": DomainWords(entity_kind="person", unit="सेंटीमीटर", value_range=(140, 195)),
    "weight": DomainWords(entity_kind="person", unit="किलो", value_range=(40, 100)),
    "speed": DomainWords(entity_kind="person", unit="किमी प्रति घंटा", value_range=(5, 120)),
    "price": DomainWords(entity_kind="item", unit="रुपये", value_range=(10, 5000)),
    "distance": DomainWords(entity_kind="place", unit="किलोमीटर", value_range=(1, 2000)),
}

ADJ_MORE = {"age": "बड़ा", "height": "लंबा", "weight": "भारी", "speed": "तेज़", "price": "महंगा", "distance": "दूर"}
ATTR_NOUN = {"age": "उम्र", "height": "लंबाई", "weight": "वज़न", "speed": "रफ़्तार", "price": "कीमत", "distance": "दूरी"}

# --- Symbolic (no explicit numeric value) rendering -----------------------

_ORDER_STATEMENT_TEMPLATES = [
    lambda a, b, adj: f"{a}, {b} से {adj} है।",
    lambda a, b, adj: f"{b} की तुलना में {a} ज़्यादा {adj} है।",
    lambda a, b, adj: f"{a} और {b} में, {a} ज़्यादा {adj} है।",
    # -- label-safe "less"-framing variants (Phase 3 refinement): restate the
    # exact same (a, b) relation the caller already fixed (a more ADJ than
    # b) from b's perspective instead of a's. This is NOT a blind word-swap
    # augmentation -- entity order (the actual label, per derive_ground_truth)
    # is never touched, only which of the two equivalent English glosses
    # ("A is more than B" / "B is less than A") gets rendered.
    lambda a, b, adj: f"{b}, {a} से कम {adj} है।",
    lambda a, b, adj: f"{a} की तुलना में {b} कम {adj} है।",
    lambda a, b, adj: f"{b} से {a} अधिक {adj} है।",
]

_MAX_QUESTION_TEMPLATES = [
    lambda adj: f"इनमें से सबसे ज़्यादा {adj} कौन है?",
    lambda adj: f"इन सबमें सबसे {adj} कौन है?",
    lambda adj: f"सबसे ज़्यादा {adj} कौन है?",
    lambda adj: f"इन सबमें सबसे अधिक {adj} कौन है?",
]

_MIN_QUESTION_TEMPLATES = [
    lambda adj: f"इनमें से सबसे कम {adj} कौन है?",
    lambda adj: f"इन सबमें सबसे कम {adj} कौन है?",
    lambda adj: f"सबसे कम {adj} कौन है?",
    lambda adj: f"इन सबमें सबसे कम {adj} कौन है, बताइए?",
]

_MID_QUESTION_TEMPLATES = [
    lambda: "इनमें से बीच में कौन है?",
    lambda: "तीनों में बीच वाला कौन है?",
]

_PAIRWISE_ORDER_QUESTION_TEMPLATES = [
    lambda x, y, adj: f"{x} और {y} में से कौन ज़्यादा {adj} है?",
    lambda x, y, adj: f"{x} और {y} में, कौन ज़्यादा {adj} है?",
    lambda x, y, adj: f"इन दोनों में से -- {x} या {y} -- कौन ज़्यादा {adj} है?",
]


def render_ordering_prompt(domain: str, entities: list[str], question_kind: str, target: tuple[int, int] | None, rng: random.Random) -> str:
    """
    Purpose: Render a symbolic-ordering example's full prompt (chained
        pairwise statements + one question), for the four families with no
        explicit numeric value (pairwise_symbolic, transitive_3,
        chain_4hop, chain_5hop). `entities` defines the relation by its
        order (entities[0] most ADJ ... entities[-1] least), established by
        generate_reasoning.py -- this function only renders text consistent
        with that order, never decides it.
    Parameters:
        domain: One of DOMAINS' keys.
        entities: Entities in strictly-descending relation order.
        question_kind: "max" | "min" | "mid" | "pairwise" (see generate_reasoning.derive_ground_truth).
        target: (i, j) index pair, required for "pairwise".
        rng: Seeded Random instance (for phrasing-variant selection).
    Return: The full prompt string, ending in ANSWER_PREFIX.
    """
    adj = ADJ_MORE[domain]
    clauses = [rng.choice(_ORDER_STATEMENT_TEMPLATES)(entities[i], entities[i + 1], adj) for i in range(len(entities) - 1)]
    rng.shuffle(clauses)  # clause order carries no meaning -- each clause is self-contained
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

_NUMERIC_STATEMENT_TEMPLATES = [
    lambda name, noun, value, unit: f"{name} की {noun} {to_devanagari_digits(value)} {unit} है।",
    lambda name, noun, value, unit: f"{name} की {noun} {to_devanagari_digits(value)} {unit} के बराबर है।",
]

_NUMERIC_MAX_QUESTION_TEMPLATES = [
    lambda noun: f"इनमें से किसकी {noun} सबसे ज़्यादा है?",
    lambda noun: f"किसकी {noun} ज़्यादा है?",
    lambda noun: f"इन सबमें से किसकी {noun} अधिक है?",
]

_NUMERIC_MIN_QUESTION_TEMPLATES = [
    lambda noun: f"इनमें से किसकी {noun} सबसे कम है?",
    lambda noun: f"किसकी {noun} कम है?",
    lambda noun: f"इन सबमें से किसकी {noun} सबसे कम है?",
]

_NUMERIC_PAIRWISE_QUESTION_TEMPLATES = [
    lambda x, y, noun: f"{x} और {y} में से किसकी {noun} ज़्यादा है?",
    lambda x, y, noun: f"{x} और {y} में, किसकी {noun} ज़्यादा है?",
]

_NUMERIC_EQUAL_QUESTION_TEMPLATES = [
    lambda x, y, noun: f"क्या {x} और {y} की {noun} बराबर है?",
    lambda x, y, noun: f"क्या {x} और {y} की {noun} एक जैसी है?",
]


def render_numeric_prompt(domain: str, entities: list[str], values: list[int], question_kind: str, target: tuple[int, int] | None, rng: random.Random) -> str:
    """
    Purpose: Render a numeric example's full prompt (explicit per-entity
        values + one question), for pairwise_numeric/numeric_multi.
    Parameters:
        domain: One of DOMAINS' keys.
        entities: Entity names (order carries no meaning -- rank comes from `values`).
        values: Numeric values aligned with `entities`.
        question_kind: "max" | "min" | "pairwise" | "equal".
        target: Required for "pairwise"/"equal".
        rng: Seeded Random instance.
    Return: The full prompt string, ending in ANSWER_PREFIX.
    """
    noun = ATTR_NOUN[domain]
    unit = DOMAINS[domain].unit
    clauses = [rng.choice(_NUMERIC_STATEMENT_TEMPLATES)(name, noun, value, unit) for name, value in zip(entities, values)]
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
