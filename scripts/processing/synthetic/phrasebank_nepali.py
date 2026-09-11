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
    # -- expanded (Phase 3 refinement): the original 60-name pool left only ~36
    # names in the train split after partition_pool's 60/20/20 split, letting
    # the model plausibly memorize name-pair statistics instead of learning
    # the comparison operation -- see report/phase3's discussion of weak
    # structural generalization on the held-out chain-5-hop family (worst for
    # Nepali of the two languages).
    "विनय", "विजयराज", "गोविन्द", "यज्ञ", "दामोदर", "केशव", "माधव", "नारायण", "भीम", "युधिष्ठिर",
    "सहदेव", "नकुल", "चन्द्र", "सूर्य", "इन्द्र", "पवन", "अग्नि", "उदय", "प्रताप", "वीर",
    "धन", "कुल", "राज", "युवराज", "रत्न", "मणि", "हरिश", "गिरीश", "अनूप", "सुरेन्द्र",
    "महेन्द्र", "नरेन्द्र", "जितेन्द्र", "भूपेन्द्र", "धर्मेन्द्र", "योगेन्द्र", "राजेन्द्र", "उपेन्द्र", "देवेन्द्र", "यादव",
    "सुदन", "सुजल", "विपिन", "सुयोग", "सुभाष", "दुर्गेश", "राजिव", "संजिव", "पंकज", "रजत",
    "अंकित", "रोहित", "मनोज", "कपिल", "अर्पित", "सुनयना", "विशाखा", "चन्द्रा", "गंगा", "जमुना",
    "कोशी", "सेती", "करुणा", "शान्ता", "उमा", "गौरी", "भवानी", "अन्नपूर्णा", "सावित्री", "राधा",
    "सीतादेवी", "गीतादेवी", "शारदा", "सुशीला", "कौशल्या", "सुनन्दा", "प्रतिभा", "अनुराधा", "मधु", "चम्पा",
    "गुलाब", "पुष्पा", "फूलमाया", "सानुमाया", "कान्छी", "जेठी", "माइली", "साइली", "ठूली", "सरला",
    "रमिला", "पवित्रा", "कान्ता", "वसन्ती", "हिमानी", "दीपा", "रूपा", "प्रिया", "अंजु", "सन्तोषी",
    "कल्याणी", "रचना", "स्वाति", "ज्योति", "मंजु", "इन्दु", "उर्मिला",
    "जगदीश", "परशुराम", "लक्ष्मण", "भरत", "दशरथ", "अंगद", "सुग्रीव", "हनुमान", "वासुदेव", "गोकुल",
    "मुकुन्द", "वल्लभ", "शंकर", "विश्वनाथ", "जानकी", "कौशिकी", "वैदेही", "रुक्मिणी", "यशोमती", "देवकी",
]

_ITEM_NAMES = [
    "सुन्तला", "केरा", "स्याउ", "किताब", "कलम", "घडी", "साइकल", "मोबाइल", "टोपी", "जुत्ता",
    "झोला", "छाता", "कुर्सी", "टेबल", "पंखा", "बत्ती", "बोरा", "भाँडा", "खेलौना", "चश्मा",
    "कप", "प्लेट", "चम्चा", "बाल्टी", "कम्बल", "तकिया", "बोतल", "डोरी", "झुम्का", "माला",
    # -- expanded (Phase 3 refinement, see _PERSON_NAMES comment above)
    "पेन्सिल", "रबर", "स्केल", "डायरी", "दराज", "झुलुवा", "ऐना", "कंघी", "साबुन", "तौलिया",
    "चप्पल", "सैन्डल", "पन्जा", "मोजा", "स्वेटर", "शल", "रुमाल", "औंठी", "हार", "बाला",
    "बुट्टा", "चुरा", "थैली", "पर्स", "साँचो", "ताल्चा", "भ्‍याकुम्‍वर", "सिँढी", "कुचो", "चिम्टा",
    "तावा", "कराही", "काँटा", "चक्कु", "गिलास", "थाल", "कचौरा", "जग", "गमला", "डोको",
    "रस्सी", "सिटी", "चंगा", "पासा", "झोलुंगे",
]  # 75 total -- kept well above the max 5 distinct entities any single family needs, even after the train/val/test partition (see partition_pool)

_PLACE_NAMES = [
    "काठमाडौं", "पोखरा", "विराटनगर", "धरान", "बुटवल", "नेपालगंज", "इटहरी", "जनकपुर", "हेटौंडा", "दमक",
    "भरतपुर", "लाहान", "गोरखा", "पाटन", "भक्तपुर", "इलाम", "तानसेन", "सुर्खेत", "जुम्ला", "ताप्लेजुङ",
    "वीरगंज", "दमौली", "तुलसीपुर", "घोराही", "लमजुङ", "स्याङ्जा", "बाग्लुङ", "पर्वत", "रामेछाप", "संखुवासभा",
    # -- expanded (Phase 3 refinement, see _PERSON_NAMES comment above)
    "धनकुटा", "ललितपुर", "पाँचथर", "तेह्रथुम", "भोजपुर", "खोटाङ", "ओखलढुङ्गा", "सोलुखुम्बु", "सिन्धुली", "उदयपुर",
    "सप्तरी", "सिराहा", "धनुषा", "महोत्तरी", "सर्लाही", "रौतहट", "बारा", "पर्सा", "चितवन", "मकवानपुर",
    "काभ्रे", "सिन्धुपाल्चोक", "रसुवा", "नुवाकोट", "धादिङ", "मुस्ताङ", "मनाङ", "तनहुँ", "डोल्पा", "म्याग्दी",
    "बागलुङ", "हुम्ला", "गुल्मी", "अर्घाखाँची", "पाल्पा", "कपिलवस्तु", "रुपन्देही", "नवलपरासी", "प्युठान", "रोल्पा",
    "सल्यान", "बाँके", "बर्दिया", "दाङ", "जाजरकोट",
]  # 75 total -- see _ITEM_NAMES comment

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
    # -- label-safe "less"-framing variants (Phase 3 refinement): restate the
    # exact same (a, b) relation the caller already fixed (a more ADJ than
    # b) from b's perspective instead of a's. This is NOT a blind word-swap
    # augmentation -- entity order (the actual label, per derive_ground_truth)
    # is never touched, only which of the two equivalent English glosses
    # ("A is more than B" / "B is less than A") gets rendered.
    lambda a, b, adj: f"{b}, {a} भन्दा कम {adj} छ।",
    lambda a, b, adj: f"{a} को तुलनामा {b} कम {adj} छ।",
    lambda a, b, adj: f"{b} भन्दा {a} बढी नै {adj} छ।",
]

_MAX_QUESTION_TEMPLATES = [
    lambda adj: f"यी मध्ये सबैभन्दा {adj} को हो?",
    lambda adj: f"यी सबैमा सबैभन्दा {adj} को हो?",
    lambda adj: f"सबैभन्दा {adj} को हो?",
    lambda adj: f"यी सबैमा सबैभन्दा बढी {adj} को हो?",
]

_MIN_QUESTION_TEMPLATES = [
    lambda adj: f"यी मध्ये सबैभन्दा कम {adj} को हो?",
    lambda adj: f"यी सबैमा सबैभन्दा कम {adj} को हो?",
    lambda adj: f"सबैभन्दा कम {adj} को हो?",
    lambda adj: f"यी मध्ये सबैभन्दा कम {adj} को हो, भन्नुहोस्?",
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

_NUMERIC_STATEMENT_TEMPLATES = [
    lambda name, noun, value, unit: f"{name} को {noun} {to_devanagari_digits(value)} {unit} छ।",
    lambda name, noun, value, unit: f"{name} को {noun} {to_devanagari_digits(value)} {unit} बराबर छ।",
]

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
