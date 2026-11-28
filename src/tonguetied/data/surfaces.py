"""How users write each slot, per language: class names, ticket status, passenger counts, times and fares.

Every surface carries a tag so results can be broken down by form (a fare in Hindi words, a time in days, a class
written as a code or as a word). Counts and days use Hindi number words as well as digits: unlike fares, they carry
no currency or multiplier, so the model has to read the bare word ("teen din" is 72 hours).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from tonguetied.language import Lang
from tonguetied.numerals import _HINDI, _en_words, available_forms, render_amount


@dataclass(frozen=True)
class Surface:
    text: str
    tag: str


CLASS_SURFACES: dict[Lang, dict[str, tuple[str, ...]]] = {
    "en": {
        "SL": ("sleeper", "SL", "sleeper class"),
        "3A": ("3AC", "3A", "third AC", "AC 3 tier"),
        "2A": ("2AC", "second AC", "AC 2 tier"),
        "1A": ("1AC", "first AC", "first class AC"),
        "CC": ("chair car", "CC", "AC chair car"),
        "EC": ("executive chair car", "EC"),
        "2S": ("second sitting", "2S"),
        "3E": ("3E", "AC 3 economy"),
    },
    "hi-Latn": {
        "SL": ("sleeper", "SL", "sleeper class", "slipar"),
        "3A": ("3AC", "third AC", "thard AC", "AC 3 tier", "3 tier AC"),
        "2A": ("2AC", "second AC", "sekand AC", "AC 2 tier"),
        "1A": ("1AC", "first AC", "farst AC"),
        "CC": ("chair car", "CC", "AC chair car"),
        "EC": ("executive chair car", "EC"),
        "2S": ("2S", "second sitting"),
        "3E": ("3E", "3 economy"),
    },
    "hi-Deva": {
        "SL": ("स्लीपर", "स्लीपर क्लास", "SL"),
        "3A": ("थर्ड एसी", "3AC", "एसी थ्री टियर"),
        "2A": ("सेकंड एसी", "2AC", "एसी टू टियर"),
        "1A": ("फर्स्ट एसी", "1AC"),
        "CC": ("चेयर कार", "एसी चेयर कार", "CC"),
        "EC": ("एग्ज़ीक्यूटिव चेयर कार", "EC"),
        "2S": ("सेकंड सिटिंग", "2S"),
        "3E": ("थर्ड इकॉनमी", "3E"),
    },
}

# Spellings that appear only in the test split: training, the rules baseline and dev never see them, so the test
# set measures reading a class name, not recalling one (Entry 2 of docs/design-log.md).
HELD_OUT_CLASS_SURFACES: dict[Lang, dict[str, tuple[str, ...]]] = {
    "en": {
        "SL": ("sleeper coach",),
        "3A": ("3rd AC", "three tier AC"),
        "2A": ("2nd AC", "two tier AC"),
        "1A": ("1st AC",),
        "CC": ("AC chair",),
        "EC": ("executive class",),
        "2S": ("2nd sitting",),
        "3E": ("3AC economy",),
    },
    "hi-Latn": {
        "SL": ("sleepar", "slpr"),
        "3A": ("teesra AC", "3rd AC"),
        "2A": ("dusra AC", "2nd AC"),
        "1A": ("1st AC",),
        "CC": ("chair kaar",),
        "EC": ("executive class",),
        "2S": ("second seating",),
        "3E": ("3 AC economy",),
    },
    "hi-Deva": {
        "SL": ("स्लीपर कोच",),
        "3A": ("थ्री एसी", "3 एसी"),
        "2A": ("टू एसी", "2 एसी"),
        "1A": ("1 एसी", "फर्स्ट क्लास एसी"),
        "CC": ("चेयरकार",),
        "EC": ("एग्जीक्यूटिव क्लास",),
        "2S": ("सेकंड सीटिंग",),
        "3E": ("3 इकॉनमी",),
    },
}

STATUS_SURFACES: dict[Lang, dict[str, tuple[str, ...]]] = {
    "en": {
        "CNF": ("confirmed", "it's confirmed", "status CNF"),
        "RAC": ("on RAC", "RAC status"),
        "WL": ("waitlisted", "on the waitlist", "WL {k}"),
    },
    "hi-Latn": {
        "CNF": ("confirm hai", "confirmed hai", "CNF hai"),
        "RAC": ("RAC mein hai", "RAC hai"),
        "WL": ("waiting mein hai", "WL {k} pe hai", "waitlist mein hai"),
    },
    "hi-Deva": {
        "CNF": ("कन्फर्म है", "कंफर्म है", "CNF है"),
        "RAC": ("RAC में है", "आरएसी में है"),
        "WL": ("वेटिंग में है", "वेटिंग लिस्ट में है", "WL {k} पर है"),
    },
}

QUOTA_CLAUSES: dict[Lang, tuple[str, ...]] = {
    "en": ("booked in Tatkal", "it's a Tatkal ticket"),
    "hi-Latn": ("tatkal mein book kiya tha", "tatkal ka ticket hai"),
    "hi-Deva": ("तत्काल में बुक किया था", "तत्काल का टिकट है"),
}

# The fare forms each language's users write (the rest of `available_forms` do not occur in that language).
FARE_FORMS: dict[Lang, tuple[str, ...]] = {
    "en": ("digits", "indian_commas", "rupee_symbol", "rs_prefix", "k_suffix", "digits_with_en_words", "en_words"),
    "hi-Latn": (
        "digits",
        "indian_commas",
        "rupee_symbol",
        "rs_prefix",
        "k_suffix",
        "digits_with_words",
        "hi_latn_words",
        "hi_latn_fraction",
    ),
    "hi-Deva": ("digits", "indian_commas", "rupee_symbol", "deva_digits", "hi_deva_words", "hi_deva_fraction"),
}

# Rough per-passenger fares by class (rupees), for realistic totals.
FARE_RANGES = {
    "SL": (250, 1400),
    "3A": (700, 3400),
    "3E": (650, 3000),
    "2A": (1100, 4800),
    "1A": (2400, 8500),
    "CC": (450, 2400),
    "EC": (1100, 4400),
    "2S": (90, 600),
}

_DEVA_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")


def count_word(n: int, lang: Lang, rng: random.Random) -> tuple[str, str]:
    """A small count (passengers, days, hours) as digits or a number word: (text, tag)."""
    choice = rng.random()
    if lang == "en":
        return (str(n), "digits") if choice < 0.6 else (_en_words(n), "words")
    if lang == "hi-Latn":
        return (str(n), "digits") if choice < 0.5 else (_HINDI[n][0][0], "words")
    if choice < 0.4:
        return str(n), "digits"
    if choice < 0.6:
        return str(n).translate(_DEVA_DIGITS), "deva_digits"
    return _HINDI[n][1][0], "words"


def class_surface(code: str, lang: Lang, rng: random.Random, held_out: bool = False) -> Surface:
    if held_out and rng.random() < 0.6:
        return Surface(rng.choice(HELD_OUT_CLASS_SURFACES[lang][code]), "class:held_out")
    text = rng.choice(CLASS_SURFACES[lang][code])
    is_code = text.replace(" ", "").isascii() and text.upper() == text and len(text) <= 4
    return Surface(text, "class:code" if is_code else "class:word")


def status_surface(status: str, lang: Lang, rng: random.Random) -> Surface:
    text = rng.choice(STATUS_SURFACES[lang][status])
    if "{k}" in text:
        text = text.format(k=rng.randint(3, 60))
    return Surface(text, f"status:{status}")


def pax_surface(n: int, lang: Lang, rng: random.Random) -> Surface:
    if n == 1:
        options = {
            "en": ("just me", "one passenger", "single passenger"),
            "hi-Latn": ("sirf main travel kar raha hoon", "ek hi passenger hai", "single ticket hai"),
            "hi-Deva": ("सिर्फ़ मैं जा रहा हूँ", "एक ही यात्री है", "सिंगल टिकट है"),
        }[lang]
        return Surface(rng.choice(options), "pax:one")
    word, tag = count_word(n, lang, rng)
    options = {
        "en": ("{n} passengers", "for {n} people", "{n} of us"),
        "hi-Latn": ("{n} log hain", "hum {n} log hain", "{n} passengers ka ticket hai"),
        "hi-Deva": ("{n} लोग हैं", "हम {n} लोग हैं", "{n} यात्रियों का टिकट है"),
    }[lang]
    return Surface(rng.choice(options).format(n=word), f"pax:{tag}")


# Hours that stay clear of the 72 / 24 / 8 hour boundaries, by window, and day counts that do too.
HOURS_BY_WINDOW = {
    "flat": (80, 90, 100, 120, 150, 200),
    "pct25": (30, 36, 40, 50, 60),
    "pct50": (10, 12, 15, 18, 20),
    "none": (2, 3, 5, 6),
}
DAYS_BY_WINDOW = {"flat": (4, 5, 6, 7, 10), "pct25": (2,)}


def hours_surface(window: str, lang: Lang, rng: random.Random) -> tuple[float, Surface]:
    """(hours before departure, how the user says it), with the hours inside `window`."""
    choice = rng.random()
    if window in DAYS_BY_WINDOW and choice < 0.45:
        days = rng.choice(DAYS_BY_WINDOW[window])
        word, tag = count_word(days, lang, rng)
        unit = {"en": "days", "hi-Latn": "din", "hi-Deva": "दिन"}[lang]
        return days * 24.0, Surface(f"{word} {unit}", f"hours:days_{tag}")
    if window == "pct25" and choice < 0.6:
        hours, text = rng.choice(
            {
                "en": ((36.0, "a day and a half"), (60.0, "two and a half days")),
                "hi-Latn": ((36.0, "dedh din"), (60.0, "dhai din")),
                "hi-Deva": ((36.0, "डेढ़ दिन"), (60.0, "ढाई दिन")),
            }[lang]
        )
        return hours, Surface(text, "hours:fraction_days")
    hours = rng.choice(HOURS_BY_WINDOW[window])
    if hours < 100:
        word, tag = count_word(hours, lang, rng)
    else:
        word, tag = str(hours), "digits"
    unit = {"en": "hours", "hi-Latn": "ghante", "hi-Deva": "घंटे"}[lang]
    return float(hours), Surface(f"{word} {unit}", f"hours:{tag}")


def fare_value(code: str, passengers: int, rng: random.Random, prefer_fraction: bool) -> int:
    lo, hi = FARE_RANGES[code]
    total = rng.randint(lo, hi) * passengers
    if prefer_fraction:
        step = 250 if total >= 1000 else 25
        return max(step, round(total / step) * step)
    return max(5, round(total / 5) * 5)


def fare_surface(value: int, lang: Lang, rng: random.Random) -> Surface:
    forms = [f for f in FARE_FORMS[lang] if f in available_forms(value)]
    fraction = [f for f in forms if f.endswith("fraction")]
    form = fraction[0] if fraction and rng.random() < 0.5 else rng.choice(forms)
    return Surface(render_amount(value, form), f"fare:{form}")
