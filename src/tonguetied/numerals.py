"""Indian amounts as people write them, parsed and rendered.

Covers ASCII and Devanagari digits, Indian (1,50,000) and western (150,000) comma grouping, `k` and `L` suffixes,
Hindi number words in Devanagari and in romanized spelling (with common spelling variants), English number words, the
Indian multipliers (sau, hazaar, lakh, crore, arab) and the fractional forms (sawa, saadhe, paune, dedh, dhai, aadha).

`find_amounts` finds every amount in a text with its span; `parse_amount` reads one amount; `normalize_amount` turns a
tool argument (an int, a float or any of the string forms) into a Decimal; `render_amount` writes a value in a named
surface form, for generating data. Every render form round-trips through `parse_amount` (property-tested).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

# --- tables ---------------------------------------------------------------------------------------------------------

# Hindi 0-99: romanized spellings (the first is the one `render_amount` writes) and Devanagari spellings.
_HINDI: dict[int, tuple[tuple[str, ...], tuple[str, ...]]] = {
    0: (("shunya", "sifar"), ("शून्य",)),
    1: (("ek",), ("एक",)),
    2: (("do",), ("दो",)),
    3: (("teen", "tin"), ("तीन",)),
    4: (("chaar", "char"), ("चार",)),
    5: (("paanch", "panch"), ("पाँच", "पांच")),
    6: (("chhah", "chhe", "chah", "che", "chheh"), ("छह", "छः", "छे")),
    7: (("saat", "sat"), ("सात",)),
    8: (("aath", "ath"), ("आठ",)),
    9: (("nau", "nao"), ("नौ",)),
    10: (("das", "dus"), ("दस",)),
    11: (("gyaarah", "gyarah", "gyara", "gyaara"), ("ग्यारह",)),
    12: (("baarah", "barah", "bara", "baara"), ("बारह",)),
    13: (("terah", "tera"), ("तेरह",)),
    14: (("chaudah", "chauda", "choudah"), ("चौदह",)),
    15: (("pandrah", "pandra", "pandhrah"), ("पंद्रह", "पन्द्रह")),
    16: (("solah", "sola"), ("सोलह",)),
    17: (("satrah", "satra", "sattrah"), ("सत्रह",)),
    18: (("athaarah", "atharah", "athara", "attharah"), ("अठारह",)),
    19: (("unnees", "unnis", "unees"), ("उन्नीस",)),
    20: (("bees", "bis"), ("बीस",)),
    21: (("ikkees", "ikkis"), ("इक्कीस",)),
    22: (("baaees", "bais", "baais"), ("बाईस",)),
    23: (("teyees", "teis", "teyis"), ("तेईस",)),
    24: (("chaubees", "chaubis", "chobis"), ("चौबीस",)),
    25: (("pachchees", "pachis", "pachees", "pacchis"), ("पच्चीस",)),
    26: (("chhabbees", "chabbis", "chhabbis"), ("छब्बीस",)),
    27: (("sattaaees", "sattais", "sattaees"), ("सत्ताईस",)),
    28: (("atthaaees", "atthais", "athais"), ("अट्ठाईस", "अठ्ठाईस")),
    29: (("untees", "untis"), ("उनतीस", "उन्तीस")),
    30: (("tees", "tis"), ("तीस",)),
    31: (("ikattees", "iktis", "ikattis"), ("इकतीस", "इकत्तीस")),
    32: (("battees", "battis"), ("बत्तीस",)),
    33: (("taintees", "taintis", "tetis"), ("तैंतीस", "तेतीस")),
    34: (("chauntees", "chauntis", "chontis"), ("चौंतीस", "चौतीस")),
    35: (("paintees", "paintis", "pentis"), ("पैंतीस",)),
    36: (("chhattees", "chhattis", "chattis"), ("छत्तीस",)),
    37: (("saintees", "saintis", "sentis"), ("सैंतीस",)),
    38: (("adtees", "adtis", "artis"), ("अड़तीस",)),
    39: (("untaalees", "untalis", "unchalis"), ("उनतालीस", "उन्तालीस")),
    40: (("chaalees", "chalis"), ("चालीस",)),
    41: (("iktaalees", "iktalis"), ("इकतालीस",)),
    42: (("bayaalees", "bayalis", "biyalis"), ("बयालीस", "बियालीस")),
    43: (("taintaalees", "taintalis", "tetalis"), ("तैंतालीस", "तेतालीस")),
    44: (("chavaalees", "chavalis", "chawalis"), ("चवालीस", "चौवालीस")),
    45: (("paintaalees", "paintalis", "pentalis"), ("पैंतालीस",)),
    46: (("chhiyaalees", "chhiyalis", "chiyalis"), ("छियालीस",)),
    47: (("saintaalees", "saintalis", "sentalis"), ("सैंतालीस",)),
    48: (("adtaalees", "adtalis", "artalis"), ("अड़तालीस",)),
    49: (("unchaas", "unchas"), ("उनचास",)),
    50: (("pachaas", "pachas"), ("पचास",)),
    51: (("ikyaavan", "ikyavan", "ikyawan"), ("इक्यावन",)),
    52: (("baavan", "bavan", "bawan"), ("बावन",)),
    53: (("tirpan", "tirepan"), ("तिरपन", "तिरेपन")),
    54: (("chauvan", "chauwan", "chouvan"), ("चौवन", "चौव्वन")),
    55: (("pachpan",), ("पचपन",)),
    56: (("chhappan", "chappan"), ("छप्पन",)),
    57: (("sattaavan", "sattavan", "sattawan"), ("सत्तावन",)),
    58: (("atthaavan", "atthavan", "athawan"), ("अट्ठावन",)),
    59: (("unsath", "unsaath"), ("उनसठ",)),
    60: (("saath", "sath"), ("साठ",)),
    61: (("iksath", "iksaath"), ("इकसठ",)),
    62: (("baasath", "basath"), ("बासठ",)),
    63: (("tirsath", "tresath"), ("तिरसठ", "तिरेसठ")),
    64: (("chaunsath", "chausath", "chonsath"), ("चौंसठ", "चौसठ")),
    65: (("painsath", "pensath"), ("पैंसठ",)),
    66: (("chhiyaasath", "chhiyasath", "chiyasath"), ("छियासठ",)),
    67: (("sadsath", "sarsath"), ("सड़सठ", "सरसठ")),
    68: (("adsath", "arsath"), ("अड़सठ",)),
    69: (("unhattar",), ("उनहत्तर",)),
    70: (("sattar",), ("सत्तर",)),
    71: (("ikhattar", "ikahattar"), ("इकहत्तर",)),
    72: (("bahattar",), ("बहत्तर",)),
    73: (("tihattar",), ("तिहत्तर",)),
    74: (("chauhattar",), ("चौहत्तर",)),
    75: (("pachhattar", "pachattar"), ("पचहत्तर",)),
    76: (("chhihattar", "chihattar"), ("छिहत्तर",)),
    77: (("satattar", "sathattar"), ("सतहत्तर",)),
    78: (("athhattar", "athattar"), ("अठहत्तर",)),
    79: (("unaasi", "unasi", "unyasi"), ("उन्यासी", "उनासी")),
    80: (("assi",), ("अस्सी",)),
    81: (("ikyaasi", "ikyasi"), ("इक्यासी",)),
    82: (("bayaasi", "bayasi", "biyasi"), ("बयासी",)),
    83: (("tiraasi", "tirasi"), ("तिरासी",)),
    84: (("chauraasi", "chaurasi"), ("चौरासी",)),
    85: (("pachaasi", "pachasi"), ("पचासी",)),
    86: (("chhiyaasi", "chhiyasi"), ("छियासी",)),
    87: (("sattaasi", "sattasi"), ("सत्तासी",)),
    88: (("atthaasi", "atthasi"), ("अट्ठासी",)),
    89: (("navaasi", "navasi", "nawasi"), ("नवासी",)),
    90: (("nabbe",), ("नब्बे",)),
    91: (("ikyaanave", "ikyanave"), ("इक्यानवे",)),
    92: (("baanave", "banave"), ("बानवे",)),
    93: (("tiraanave", "tiranave"), ("तिरानवे",)),
    94: (("chauraanave", "chauranave"), ("चौरानवे",)),
    95: (("pachaanave", "pachanave"), ("पचानवे",)),
    96: (("chhiyaanave", "chhiyanave"), ("छियानवे",)),
    97: (("sattaanave", "sattanave"), ("सत्तानवे",)),
    98: (("atthaanave", "atthanave"), ("अट्ठानवे",)),
    99: (("ninyaanave", "ninyanave"), ("निन्यानवे",)),
}

_EN_UNITS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_EN_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

# Multipliers. `sau`/`hundred` multiplies the group in progress; the others close a group.
_HUNDRED = ("sau", "सौ", "hundred")
_MULTIPLIERS: dict[str, int] = {
    **{w: 1000 for w in ("hazaar", "hazar", "hajar", "hajaar", "hazzar", "हज़ार", "हजार", "thousand")},
    **{w: 100_000 for w in ("lakh", "lakhs", "lac", "lacs", "laakh", "लाख")},
    **{w: 1_000_000 for w in ("million",)},
    **{w: 10_000_000 for w in ("crore", "crores", "cr", "karod", "karor", "करोड़", "करोड")},
    **{w: 1_000_000_000 for w in ("arab", "अरब", "billion")},
}

# Fractional words: a fixed value, or an offset applied to the number that follows.
_FIXED_FRACTIONS: dict[str, Decimal] = {
    **{w: Decimal("1.5") for w in ("dedh", "derh", "dedha", "डेढ़", "डेढ")},
    **{w: Decimal("2.5") for w in ("dhai", "dhaai", "adhai", "ढाई")},
    **{w: Decimal("0.5") for w in ("aadha", "adha", "aadhe", "आधा", "half")},
}
_OFFSETS: dict[str, Decimal] = {
    **{w: Decimal("0.25") for w in ("sawa", "sava", "savaa", "sawaa", "सवा")},
    **{w: Decimal("0.5") for w in ("saadhe", "sadhe", "saade", "saarhe", "sade", "साढ़े", "साढे")},
    **{w: Decimal("-0.25") for w in ("paune", "pone", "paun", "पौने")},
}

CURRENCY_WORDS = frozenset(
    [
        "rs",
        "rs.",
        "inr",
        "rupaye",
        "rupaiye",
        "rupees",
        "rupee",
        "rupay",
        "rupye",
        "rupiya",
        "rupya",
        "rupaya",
        "rupaiya",
        "rupiye",
        "rupaye.",
        "रुपये",
        "रुपए",
        "रुपया",
        "रुपय",
        "रु",
        "रु.",
        # long-u misspellings, as common as the correct ones
        "रूपये",
        "रूपए",
        "रूपया",
        "रू",
        "रू.",
    ]
)
_FILLERS = frozenset({"aur", "and", "और"})

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def _variants(word: str) -> set[str]:
    """Spelling variants of one romanized word: long vowels written short, w/v swapped."""
    forms = {word}
    for a, b in (("aa", "a"), ("ee", "i"), ("oo", "u"), ("w", "v"), ("v", "w")):
        forms |= {f.replace(a, b) for f in forms}
    return forms


# Precomposed nukta letters (क़ ख़ ग़ ज़ ड़ ढ़ फ़ य़, U+0958-U+095F): many keyboards type these instead of letter + nukta.
_NUKTA_LETTERS = str.maketrans("\u0958\u0959\u095a\u095b\u095c\u095d\u095e\u095f", "कखगजडढफय")
_JOINERS = str.maketrans("", "", "\u200c\u200d")


def _normalize_deva(word: str) -> str:
    """Devanagari spelling noise: drop the nukta (combining or precomposed) and joiners, chandrabindu as anusvara."""
    return word.translate(_NUKTA_LETTERS).translate(_JOINERS).replace("़", "").replace("ँ", "ं")


def _build_word_table() -> tuple[dict[str, int], frozenset[str]]:
    table: dict[str, int] = {}
    ambiguous: set[str] = set()

    def add(form: str, value: int) -> None:
        if form in table and table[form] != value:
            ambiguous.add(form)
        table.setdefault(form, value)

    for value, (roman, deva) in _HINDI.items():
        for word in roman:
            for form in _variants(word):
                add(form, value)
        for word in deva:
            add(_normalize_deva(word), value)
    for value, word in enumerate(_EN_UNITS):
        add(word, value)
    for word, value in _EN_TENS.items():
        add(word, value)
    for form in ambiguous:
        del table[form]
    return table, frozenset(ambiguous)


_WORDS, AMBIGUOUS_WORDS = _build_word_table()
_MULT = {_normalize_deva(k): v for k, v in _MULTIPLIERS.items()}
_HUNDREDS = frozenset(_normalize_deva(w) for w in _HUNDRED)
_FIXED = {_normalize_deva(k): v for k, v in _FIXED_FRACTIONS.items()}
_OFFS = {_normalize_deva(k): v for k, v in _OFFSETS.items()}
_CURRENCY = frozenset(_normalize_deva(w) for w in CURRENCY_WORDS)

# --- tokenizing -----------------------------------------------------------------------------------------------------

_TOKEN = re.compile(
    # Commas only inside a digit grouping (1,500 / 1,50,000 / 1,500,000), so "4500,3 ghante" is two numbers, not 45003.
    # A bare ".5" counts only after a space or at the start, so "₹.4500" stays 4500.
    r"(?P<num>(?:\d{1,3}(?:,\d{2,3})*,\d{3}(?!\d)|\d+)(?:\.\d+)?|(?<![\w.₹])\.\d+)"
    r"(?P<suffix>(?:\s?[kK]|[Ll])(?![A-Za-z]))?"
    r"|(?P<rupee>₹)"
    r"|(?P<word>[A-Za-zऀ-ॣ॰-ॿ][A-Za-zऀ-ॣ॰-ॿ\u200c\u200d]*\.?)"
)


@dataclass(frozen=True)
class _Tok:
    kind: str  # num, word-number, hundred, mult, fixed, offset, currency, filler, other
    text: str
    start: int
    end: int
    value: Decimal = Decimal(0)


def _classify(text: str) -> list[_Tok]:
    ascii_digits = text.translate(_DEVANAGARI_DIGITS)  # 1:1 characters, so spans stay valid
    toks: list[_Tok] = []
    for m in _TOKEN.finditer(ascii_digits):
        start, end = m.span()
        if m.group("num"):
            raw = m.group("num")
            try:
                value = Decimal(raw.replace(",", ""))
            except InvalidOperation:
                continue
            suffix = m.group("suffix") or ""
            spaced_k = None
            # "45 k" is 45,000, but "4500 k liye" is Hinglish "ke": nobody writes thousands of thousands that way
            if suffix[:1].isspace() and len(raw.split(".")[0].replace(",", "")) > 3:
                spaced_k = _Tok("other", text[end - 1 : end], end - 1, end)
                end, suffix = m.end("num"), ""
            if suffix.strip().lower() == "k":
                value *= 1000
            elif suffix.lower() == "l":
                value *= 100_000
            toks.append(_Tok("num", text[start:end], start, end, value))
            if spaced_k:
                toks.append(spaced_k)
        elif m.group("rupee"):
            toks.append(_Tok("currency", "₹", start, end))
        else:
            raw = m.group("word")
            key = _normalize_deva(raw.lower())
            bare = key.rstrip(".")
            if key in _CURRENCY or bare in _CURRENCY:
                toks.append(_Tok("currency", raw, start, end))
                continue
            if raw.endswith("."):  # a sentence-final word: drop the period from the span
                end -= 1
            if bare in _HUNDREDS:
                toks.append(_Tok("hundred", raw, start, end))
            elif bare in _MULT:
                toks.append(_Tok("mult", raw, start, end, Decimal(_MULT[bare])))
            elif bare in _FIXED:
                toks.append(_Tok("fixed", raw, start, end, _FIXED[bare]))
            elif bare in _OFFS:
                toks.append(_Tok("offset", raw, start, end, _OFFS[bare]))
            elif bare in _WORDS:
                toks.append(_Tok("word", raw, start, end, Decimal(_WORDS[bare])))
            elif bare in _FILLERS:
                toks.append(_Tok("filler", raw, start, end))
            else:
                toks.append(_Tok("other", raw, start, end))
    return toks


# --- parsing --------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Amount:
    value: Decimal
    start: int
    end: int
    text: str
    anchored: bool  # carries a digit, a multiplier, a fractional word or a currency marker

    @property
    def is_integral(self) -> bool:
        return self.value == self.value.to_integral_value()


_NUMERIC_KINDS = {"num", "word", "hundred", "mult", "fixed", "offset"}


def _en_compound(prev: _Tok | None, tok: _Tok) -> bool:
    """English tens + unit ("twenty five"): one number. Hindi has a word for every number below 100."""
    return (
        prev is not None
        and prev.kind == "word"
        and prev.text.lower() in _EN_TENS
        and tok.kind == "word"
        and 0 < tok.value < 10
    )


def _starts_new_amount(prev: _Tok | None, tok: _Tok) -> bool:
    """Two adjacent number tokens that do not combine into one amount ("1500 2000", "do teen")."""
    if prev is None or prev.kind not in {"num", "word", "fixed"}:
        return False
    if tok.kind == "num":
        return True
    if tok.kind == "word":
        return not _en_compound(prev, tok)
    return tok.kind in {"fixed", "offset"}


def _evaluate(run: list[_Tok]) -> Decimal | None:
    total = Decimal(0)
    current: Decimal | None = None
    offset: Decimal | None = None
    for tok in run:
        if tok.kind in {"num", "word"}:
            n = tok.value
            if offset is not None:
                n, offset = n + offset, None
            current = (current or Decimal(0)) + n
        elif tok.kind == "fixed":
            current = tok.value
        elif tok.kind == "offset":
            offset = tok.value
        elif tok.kind == "hundred":
            base = current if current is not None else Decimal(1) + (offset or 0)
            offset = None
            current = base * 100
        elif tok.kind == "mult":
            base = current if current is not None else Decimal(1) + (offset or 0)
            offset = None
            total += base * tok.value
            current = None
    if offset is not None:  # a dangling "sawa" with nothing after it
        return None
    return total + (current or Decimal(0))


def find_amounts(text: str, *, anchored_only: bool = True) -> list[Amount]:
    """Every amount in `text`, left to right.

    A run of bare number words ("do log", "teen ghante") is a count, not an amount: with `anchored_only` it is kept
    only when it has a multiplier, a fractional word or a currency marker next to it. Digits always count.
    """
    toks = _classify(text)
    runs: list[tuple[list[_Tok], bool]] = []
    run: list[_Tok] = []
    currency_before = False

    def close(currency_after: bool) -> None:
        nonlocal run
        if run:
            has_anchor = any(t.kind in {"num", "mult", "hundred", "fixed", "offset"} for t in run)
            runs.append((run, has_anchor or currency_before or currency_after))
        run = []

    prev: _Tok | None = None
    last_end = 0
    for i, tok in enumerate(toks):
        gap = text[last_end : tok.start] if i else ""
        last_end = tok.end
        if run and gap.strip() and not (gap == "-" and _en_compound(prev, tok)):
            # punctuation between two tokens ends an amount: "23 hazaar, 3 ghante" (but "twenty-five" is one)
            close(False)
            currency_before = False
            prev = None
        if tok.kind in _NUMERIC_KINDS:
            if run and _starts_new_amount(prev, tok):
                close(False)
                currency_before = False
            run.append(tok)
            prev = tok
            continue
        if tok.kind == "filler" and run and i + 1 < len(toks) and toks[i + 1].kind in _NUMERIC_KINDS:
            continue  # "do lakh aur pachaas hazaar"
        if tok.kind == "currency":
            if run:
                close(True)
                currency_before = False
            else:
                currency_before = True
            prev = None
            continue
        close(False)
        currency_before = False
        prev = None
    close(False)

    amounts: list[Amount] = []
    for toks_run, anchored in runs:
        if anchored_only and not anchored:
            continue
        value = _evaluate(toks_run)
        if value is None:
            continue
        start, end = toks_run[0].start, toks_run[-1].end
        amounts.append(Amount(value, start, end, text[start:end], anchored))
    return amounts


_MINUS_BEFORE = re.compile(r"[-\u2212]\s*(?:₹|rs\.?|inr)?\s*$", re.IGNORECASE)


def parse_amount(text: str) -> Decimal | None:
    """The single amount `text` writes, or None if it has none or more than one."""
    found = find_amounts(text, anchored_only=False)
    if len(found) != 1:
        return None
    if _MINUS_BEFORE.search(text[: found[0].start]):  # "-4500" is not 4500; amounts are never negative
        return None
    leftover = (text[: found[0].start] + " " + text[found[0].end :]).lower()
    for tok in _classify(leftover):
        if tok.kind not in {"currency", "filler"} and tok.text.lower().rstrip(".") not in {"only", "sirf", "bas"}:
            return None
    return found[0].value


def normalize_amount(value: object) -> Decimal | None:
    """A tool argument as a Decimal: ints and floats as they are, strings in any form `parse_amount` reads."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, Decimal):
        return value
    if isinstance(value, str):
        return parse_amount(value.strip())
    return None


def amounts_in(text: str) -> set[Decimal]:
    """The values of every amount in `text` (anchored or not), for checking that a reply states a number."""
    return {a.value for a in find_amounts(text, anchored_only=False)}


# --- rendering (for generating data) --------------------------------------------------------------------------------

RENDER_FORMS = (
    "digits",
    "indian_commas",
    "rupee_symbol",
    "rs_prefix",
    "k_suffix",
    "digits_with_words",
    "digits_with_en_words",
    "hi_latn_words",
    "hi_latn_fraction",
    "hi_deva_words",
    "hi_deva_fraction",
    "deva_digits",
    "en_words",
)


def indian_commas(n: int) -> str:
    """1500 -> 1,500; 150000 -> 1,50,000; 12345678 -> 1,23,45,678."""
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups + [tail])


def _hi_word(n: int, deva: bool) -> str:
    roman, devanagari = _HINDI[n]
    return devanagari[0] if deva else roman[0]


def _en_below_thousand(n: int) -> list[str]:
    words: list[str] = []
    if n >= 100:
        words += [_EN_UNITS[n // 100], "hundred"]
        n %= 100
    if n >= 20:
        tens = next(w for w, v in _EN_TENS.items() if v == n - n % 10)
        words.append(tens)
        n %= 10
        if n:
            words.append(_EN_UNITS[n])
    elif n:
        words.append(_EN_UNITS[n])
    return words


def _indian_groups(n: int) -> list[tuple[int, str]]:
    """n split into (count, unit) groups: crore, lakh, hazaar, sau and the rest."""
    parts = []
    for unit, size in (("crore", 10_000_000), ("lakh", 100_000), ("hazaar", 1000), ("sau", 100)):
        count, n = divmod(n, size)
        if count:
            parts.append((count, unit))
    if n:
        parts.append((n, ""))
    return parts


_DEVA_UNIT = {"crore": "करोड़", "lakh": "लाख", "hazaar": "हज़ार", "sau": "सौ", "": ""}


def _hindi_words(n: int, deva: bool) -> str | None:
    if n == 0:
        return _hi_word(0, deva)
    words = []
    for count, unit in _indian_groups(n):
        if count >= 100:  # more than 99 crore: no single Hindi word for the count
            return None
        words.append(_hi_word(count, deva))
        if unit:
            words.append(_DEVA_UNIT[unit] if deva else unit)
    return " ".join(words)


_FRACTION_WORDS = {
    "roman": {"sawa": "sawa", "saadhe": "saadhe", "paune": "paune", "dedh": "dedh", "dhai": "dhai"},
    "deva": {"sawa": "सवा", "saadhe": "साढ़े", "paune": "पौने", "dedh": "डेढ़", "dhai": "ढाई"},
}


def _hindi_fraction(n: int, deva: bool) -> str | None:
    """A value written with a fractional word, if it has one: 1500 dedh hazaar, 350 saadhe teen sau."""
    words = _FRACTION_WORDS["deva" if deva else "roman"]
    for unit, size in (("crore", 10_000_000), ("lakh", 100_000), ("hazaar", 1000), ("sau", 100)):
        if n % (size // 4) or n < size:
            continue
        quarters = n * 4 // size  # n in quarter units
        whole, frac = divmod(quarters, 4)
        if unit == "sau" and whole >= 9:  # "saadhe teen sau" is natural, "paune unchaas sau" is not
            continue
        unit_word = _DEVA_UNIT[unit] if deva else unit
        if quarters == 6:
            return f"{words['dedh']} {unit_word}"
        if quarters == 10:
            return f"{words['dhai']} {unit_word}"
        if frac == 1 and whole < 100:
            return (
                f"{words['sawa']} {unit_word}" if whole == 1 else f"{words['sawa']} {_hi_word(whole, deva)} {unit_word}"
            )
        if frac == 2 and 3 <= whole < 100:
            return f"{words['saadhe']} {_hi_word(whole, deva)} {unit_word}"
        if frac == 3 and whole + 1 < 100:
            return f"{words['paune']} {_hi_word(whole + 1, deva)} {unit_word}"
    return None


def _en_words(n: int) -> str:
    if n == 0:
        return "zero"
    words = []
    for size, name in ((10_000_000, "crore"), (100_000, "lakh"), (1000, "thousand")):
        count, n = divmod(n, size)
        if count:
            words += _en_below_thousand(count) if count < 1000 else [str(count)]
            words.append(name)
    words += _en_below_thousand(n)
    return " ".join(words)


def available_forms(n: int) -> list[str]:
    """The render forms that can write `n` (an integer >= 0)."""
    forms = ["digits", "indian_commas", "rupee_symbol", "rs_prefix", "deva_digits", "en_words"]
    if n >= 1000 and n % 100 == 0:
        forms.append("k_suffix")
    if n >= 1000:
        forms += ["digits_with_words", "digits_with_en_words"]
    if _hindi_words(n, deva=False) is not None:
        forms += ["hi_latn_words", "hi_deva_words"]
    if _hindi_fraction(n, deva=False) is not None:
        forms += ["hi_latn_fraction", "hi_deva_fraction"]
    return forms


def render_amount(n: int, form: str) -> str:
    """`n` written in `form` (one of `available_forms(n)`)."""
    if n < 0:
        raise ValueError("amounts are non-negative")
    if form == "digits":
        return str(n)
    if form == "indian_commas":
        return indian_commas(n)
    if form == "rupee_symbol":
        return f"₹{indian_commas(n)}"
    if form == "rs_prefix":
        return f"Rs {indian_commas(n)}"
    if form == "deva_digits":
        return indian_commas(n).translate(str.maketrans("0123456789", "०१२३४५६७८९"))
    if form == "en_words":
        return _en_words(n)
    if form == "k_suffix" and n >= 1000 and n % 100 == 0:
        thousands = Decimal(n) / 1000
        return f"{thousands.normalize():f}k"
    if form == "digits_with_words" and n >= 1000:
        parts = []
        for count, unit in _indian_groups(n):
            parts.append(f"{count} {unit}".strip() if unit != "sau" else str(count * 100))
        # merge "N sau" and the rest into one digit group: 18 lakh 84 hazaar 240
        text = " ".join(parts)
        return re.sub(r"(\d+)00 (\d+)$", lambda m: str(int(m.group(1)) * 100 + int(m.group(2))), text)
    if form == "digits_with_en_words" and n >= 1000:
        return render_amount(n, "digits_with_words").replace("hazaar", "thousand")
    if form in {"hi_latn_words", "hi_deva_words"}:
        words = _hindi_words(n, deva=form == "hi_deva_words")
        if words is not None:
            return words
    if form in {"hi_latn_fraction", "hi_deva_fraction"}:
        words = _hindi_fraction(n, deva=form == "hi_deva_fraction")
        if words is not None:
            return words
    raise ValueError(f"form {form!r} cannot write {n}")


def all_number_words() -> Iterable[str]:
    """Every word form the parser reads as a number below 100 (for tests and data checks)."""
    return _WORDS.keys()
