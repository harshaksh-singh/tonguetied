"""Which language a message is in, and whether a reply answers in the user's language.

Three labels: `en` (English), `hi-Deva` (Hindi in Devanagari) and `hi-Latn` (Hindi or Hinglish in Latin script).
Romanized Hindi is told from English by its function words, so a Hinglish message needs at least two of them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

Lang = Literal["en", "hi-Deva", "hi-Latn"]
LANGS: tuple[Lang, ...] = ("en", "hi-Deva", "hi-Latn")

_DEVA = re.compile(r"[ऀ-ॣ॰-ॿ]")
_DEVA_WORD = re.compile(r"[ऀ-ॣ॰-ॿ]+")
_LATIN = re.compile(r"[A-Za-z]")
_WORD = re.compile(r"[A-Za-z]+")

# Romanized Hindi function words and very common verbs; none is an English word in everyday use.
HINGLISH_MARKERS = frozenset(
    [
        "hai",
        "hain",
        "hoga",
        "hogi",
        "honge",
        "tha",
        "thi",
        "ka",
        "ki",
        "ke",
        "ko",
        "se",
        "mein",
        "mai",
        "mujhe",
        "mujhko",
        "mera",
        "meri",
        "mere",
        "hamara",
        "humara",
        "hum",
        "aap",
        "aapka",
        "aapki",
        "aapke",
        "aapko",
        "tum",
        "tumhara",
        "kya",
        "kyun",
        "kyon",
        "kaise",
        "kab",
        "kitna",
        "kitni",
        "kitne",
        "kahan",
        "kaun",
        "nahi",
        "nahin",
        "na",
        "haan",
        "ji",
        "milega",
        "milegi",
        "milenge",
        "mila",
        "mili",
        "karna",
        "karni",
        "karke",
        "karo",
        "kariye",
        "kijiye",
        "kar",
        "raha",
        "rahi",
        "rahe",
        "sakta",
        "sakti",
        "sakte",
        "chahiye",
        "chahte",
        "chahti",
        "batao",
        "bataiye",
        "bataye",
        "batayein",
        "abhi",
        "kal",
        "parso",
        "baad",
        "pehle",
        "pahle",
        "ghante",
        "ghanta",
        "din",
        "wala",
        "wali",
        "wale",
        "lekin",
        "magar",
        "agar",
        "toh",
        "bhi",
        "sirf",
        "bas",
        "thoda",
        "zyada",
        "jyada",
        "kuch",
        "koi",
        "sab",
        "ekdum",
        "bilkul",
        "accha",
        "acha",
        "theek",
        "thik",
        "hua",
        "hui",
        "hue",
        "gaya",
        "gayi",
        "paisa",
        "paise",
        "kat",
        "katega",
        "kata",
        "kategi",
        "waapas",
        "wapas",
        "liya",
        "liye",
        "lena",
        "dena",
        "diya",
        "diye",
        "mere",
        "sath",
        "saath",
        "dono",
        "yeh",
        "ye",
        "woh",
        "wo",
    ]
)

# Share of letters that must be Devanagari for a reply to count as Devanagari, and the most a Latin reply may carry.
DEVA_SHARE = 0.6


def script_shares(text: str) -> tuple[int, int]:
    """(Devanagari letters, Latin letters) in `text`."""
    return len(_DEVA.findall(text)), len(_LATIN.findall(text))


def hinglish_markers(text: str) -> int:
    return sum(1 for w in _WORD.findall(text.lower()) if w in HINGLISH_MARKERS)


def detect(text: str) -> Lang:
    deva, latin = script_shares(text)
    # Devanagari-led: product names and codes in Latin letters are common inside Hindi sentences
    if deva and deva / (deva + latin) >= 0.4:
        return "hi-Deva"
    words = _WORD.findall(text.lower())
    markers = sum(1 for w in words if w in HINGLISH_MARKERS)
    if markers >= 2 or (words and markers / len(words) >= 0.25):
        return "hi-Latn"
    # Hindi words in Devanagari around English loanwords in Latin letters ("मेरा ticket cancel करो"): the Latin
    # letters outnumber the Devanagari ones, but the Hindi is in Devanagari
    deva_words = len(_DEVA_WORD.findall(text))
    if deva_words and deva_words * 3 >= deva_words + len(words):
        return "hi-Deva"
    return "en"


def conversation_lang(messages: Sequence[Mapping[str, Any]]) -> Lang:
    """The user's language over a conversation, read from the latest user message that carries a language signal.

    A bare answer to a clarifying question ("2", "3AC", "sleeper", "4500") says nothing about language, so it keeps
    the language of the user's last message that does. A message carries a signal when it is detected as Hindi in
    either script, or has at least three Latin words (enough to call it English). Devanagari text always detects as
    hi-Deva unless it has three or more Latin words, so it needs no separate rule. With no signal anywhere: `en`.
    """
    for m in reversed(messages):
        content = m.get("content")
        if m.get("role") != "user" or not isinstance(content, str):
            continue
        lang = detect(content)
        if lang != "en" or len(_WORD.findall(content)) >= 3:
            return lang
    return "en"


def reply_matches(user: Lang, reply: str) -> bool:
    """Does `reply` answer in the user's language?

    hi-Deva users get a reply that is mostly Devanagari; hi-Latn users get romanized Hindi (Latin script with Hindi
    function words, not a switch to Devanagari or to plain English); English users get English.
    """
    deva, latin = script_shares(reply)
    letters = deva + latin
    if not letters:
        return False
    if user == "hi-Deva":
        return deva / letters >= DEVA_SHARE
    if deva / letters > 0.2:
        return False
    if user == "hi-Latn":
        return hinglish_markers(reply) >= 2
    return hinglish_markers(reply) <= max(1, len(_WORD.findall(reply)) // 10)
