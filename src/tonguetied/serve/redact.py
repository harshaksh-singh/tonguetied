"""PII redaction applied before anything is stored or sent to tracing.

The workflow never needs an identifier, so redaction can be aggressive: emails, UPI IDs, PAN, IFSC, Indian mobile and
landline numbers (with +91, 0091 or 0 and any common grouping), PNRs (10 digits, split as "123-456-7890" or
"123 456 7890", or after a "PNR" label in any grouping), Aadhaar (12 digits), card-like and other long digit runs,
and labelled bank account numbers are replaced with a typed placeholder. Amounts survive: they have at most 9 digits
once grouping is removed, are comma-grouped or follow a currency marker, and the refund depends on them; so do dates,
times and train numbers.
Space-separated groups are the ambiguous case, so they need more evidence: a bare "98765 43210" needs a phone label or
a 91 / 0 prefix, and "1234 5678 9012" a label or a valid Aadhaar checksum, since lists of fares and times look alike.

Matching runs on a view of the text with every Unicode digit read as ASCII and space and dash variants unified (one
character for one, so spans stay valid); placeholders are spliced into the original, so unredacted text keeps the
user's own digits.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

_SPACES = "\t               　"
_ZERO_WIDTH = "​‌‍⁠﻿"
_DASHES = "‐‑‒–—―−﹣－"
_VIEW = str.maketrans({**dict.fromkeys(_SPACES + _ZERO_WIDTH, " "), **dict.fromkeys(_DASHES, "-"), "＋": "+"})


# A zero-width character between two digits is never a natural gap: read it as a hyphen, so "98765\u200b43210" stays a
# number written with a deliberate joiner rather than two space-separated amounts.
_ZW_BETWEEN_DIGITS = re.compile(rf"(?<=\d)[{_ZERO_WIDTH}]+(?=\d)")


def _view(text: str) -> str:
    text = _ZW_BETWEEN_DIGITS.sub(lambda m: "-" + " " * (len(m.group()) - 1), text)
    out = text.translate(_VIEW)
    if out.isascii():
        return out
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() and not c.isascii() else c for c in out)


# One separator inside a number: a space, or a dot or hyphen with optional spaces ("98765 - 43210").
_S = r"(?: {0,2}[.-] {0,2}| {1,2})"
_H = r"(?: {0,2}[.-] {0,2})"  # dot or hyphen only
_B = r"(?<!\d)(?<!\d[.,])"  # not the tail of a longer or comma-grouped number
_E = r"(?!\d)(?![.,]\d)"
_NOT_YEAR = r"(?<!\d[/.-]\d\d[/.-])"  # "12-11-2026 1030 1200" starts with a date's year
_INTL = r"(?:(?:\+ ?|00 ?)91|\( ?\+? ?91 ?\))"
_LETTER_B, _LETTER_E = r"(?<![A-Za-z0-9])", r"(?![A-Za-z0-9])"

# A label, then optional "no."/"number" and up to two filler words, then the number.
_NO = r"(?:\s*(?:(?:no|num|number|nambar|nmbr)(?![A-Za-z])\.?|नंबर|नम्बर|संख्या))?"
_FILLER = (
    r"(?:\s+(?:(?:is|hai|he|h|hain|ka|ki|ke|mera|meri|my|tha|karo|karein|karen|kare|kijiye|par|pe|on|at)(?![A-Za-z])"
    r"|था|है|हैं|का|की|मेरा|मेरी|करो|करें|कीजिए|पर|पे))"
)
_LABEL_TAIL = rf"{_NO}{_FILLER}{{0,2}}\s*[:#=.-]?\s*"
_GROUPS = rf"\d+(?:{_S}\d+)*"

_PNR_KW = r"(?<![A-Za-z])(?:pnr|p\.\s?n\.\s?r\.?|पीएनआर|पी\.?\s?एन\.?\s?आर\.?)(?![A-Za-z])"
_PHONE_KW = (
    r"(?<![A-Za-z])(?:phone|ph|mobile|mob|cell|call|whats\s?app|wa|contact|number|no|nambar|helpline)(?![A-Za-z])"
    r"|फ़ोन|फोन|फ़ोन|मोबाइल|नंबर|नम्बर|कॉल|व्हाट्सएप"
)
_ACCOUNT_KW = r"(?<![A-Za-z])(?:a/c|acct|account|khata)(?![A-Za-z])|खाता"
_AADHAAR_KW = r"(?<![A-Za-z])(?:aadhaa?r|adhaa?r|uid)(?![A-Za-z])|आधार"

# A number right after a currency marker is an amount; after "train" it is a train number ("train 64011 64012"). Only
# a number of at most 9 digits is spared, or a list of five-digit train numbers: "Rs 9876543210" is still a phone.
_NOT_ID_BEFORE = re.compile(
    r"(?:₹|(?<![A-Za-z])(?:rs|inr)\.?|रु\.?|रुपये"
    r"|(?<![A-Za-z])(?:train|gaadi|gadi)(?:\s*(?:no|number|nambar)(?![A-Za-z])\.?)?\s*[:#-]?"
    r"|(?:ट्रेन|गाड़ी|गाडी)(?:\s*(?:नंबर|नम्बर))?\s*[:#-]?)\s*$",
    re.IGNORECASE,
)


def _digits(s: str) -> str:
    return "".join(c for c in s if c.isdigit())


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, c in enumerate(reversed(digits)):
        d = int(c) * (2 if i % 2 else 1)
        total += d - 9 if d > 9 else d
    return total % 10 == 0


_VERHOEFF_D = [
    "0123456789",
    "1234067895",
    "2340178956",
    "3401289567",
    "4012395678",
    "5987604321",
    "6598710432",
    "7659821043",
    "8765932104",
    "9876543210",
]
_VERHOEFF_P = [
    "0123456789",
    "1576283094",
    "5803796142",
    "8916043527",
    "9453126870",
    "4286573901",
    "2793806415",
    "7046913258",
]


def _verhoeff_ok(digits: str) -> bool:
    """Aadhaar's check digit."""
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = int(_VERHOEFF_D[c][int(_VERHOEFF_P[i % 8][int(ch)])])
    return c == 0


def _amount_list(text: str, checksum: Callable[[str], bool]) -> bool:
    """Space-separated four-digit groups that read as fares ("1500 1500 2000"), not an ID.

    Fares end in 0 or 5 and never start with 0; an Aadhaar or card number fails its checksum when it is not one.
    """
    fares = all(len(g) == 4 and g.isdigit() and g[0] != "0" and g[-1] in "05" for g in text.split(" "))
    return fares and not checksum(_digits(text))


@dataclass(frozen=True)
class _Rule:
    pattern: re.Pattern[str]
    placeholder: str
    # Given the match and the view, the span to replace, or None to leave the match alone.
    span: Callable[[re.Match[str], str], tuple[int, int] | None] = lambda m, _: m.span()


_MAX_AMOUNT_DIGITS = 9


def _after_amount_marker(view: str, start: int) -> bool:
    return _NOT_ID_BEFORE.search(view, max(0, start - 16), start) is not None


def _train_numbers(text: str) -> bool:
    """Space-separated five-digit groups: a list of train numbers ("64011 64012")."""
    groups = text.split()
    return bool(groups) and all(len(g) == 5 and g.isdigit() for g in groups)


def _unless_after_marker(m: re.Match[str], view: str) -> tuple[int, int] | None:
    spared = len(_digits(m.group())) <= _MAX_AMOUNT_DIGITS and _after_amount_marker(view, m.start())
    return None if spared else m.span()


def _aadhaar(m: re.Match[str], view: str) -> tuple[int, int] | None:
    """Unlabelled 12 digits: aggressive when contiguous or joined by dots or hyphens; space-separated groups
    ("0930 1030 1130", "1500 1500 2000") are times or fares unless they pass Aadhaar's checksum."""
    if re.fullmatch(r"\d{4} {1,2}\d{4} {1,2}\d{4}", m.group()) and not _verhoeff_ok(_digits(m.group())):
        return None
    return _unless_after_marker(m, view)


def _pnr(m: re.Match[str], view: str) -> tuple[int, int] | None:
    """Unlabelled PNR; space-separated 3-3-4 groups that all read as fares ("450 300 1200") are left alone."""
    groups = m.group().split()
    if len(groups) == 3 and all(g[0] != "0" and g[-1] in "05" for g in groups):
        return None
    return _unless_after_marker(m, view)


def _unless_amounts(checksum: Callable[[str], bool]) -> Callable[[re.Match[str], str], tuple[int, int] | None]:
    def span(m: re.Match[str], view: str) -> tuple[int, int] | None:
        if _amount_list(m.group(), checksum):
            return None
        return _unless_after_marker(m, view)

    return span


def _labelled(lo: int, hi: int, first: str = "0123456789") -> Callable[[re.Match[str], str], tuple[int, int] | None]:
    """The longest run of whole digit groups after a label that holds lo..hi digits and starts with `first`."""

    def span(m: re.Match[str], view: str) -> tuple[int, int] | None:
        start = m.start("num")
        prefix = m.group("pre") or ""
        count, best = 0, None
        for g in re.finditer(r"\d+", m.group("num")[len(prefix) :]):
            count += len(g.group())
            if count > hi:
                break
            if count >= lo:
                best = start + len(prefix) + g.end()
        if best is None or m.group("num")[len(prefix) :].lstrip(" .-")[:1] not in first:
            return None
        if _after_amount_marker(view, m.start()) and _train_numbers(view[start:best]):  # "train no 64011 64012"
            return None
        return start, best

    return span


def _kw(keyword: str, pre: str = r"(?!)") -> re.Pattern[str]:
    return re.compile(rf"(?:{keyword}){_LABEL_TAIL}(?P<num>(?P<pre>{pre})?{_S}?{_GROUPS}){_E}", re.IGNORECASE)


_RULES: list[_Rule] = [
    _Rule(re.compile(r"(?<![\w.%+-])[\w.%+-]+@[\w-]+(?:\.[\w-]+)+"), "[email]"),
    _Rule(re.compile(r"(?<![\w.%+-])[\w.+-]+@[A-Za-z][A-Za-z0-9]+(?![\w-])"), "[upi]"),
    _Rule(re.compile(rf"{_LETTER_B}[A-Za-z]{{5}}\d{{4}}[A-Za-z]{_LETTER_E}"), "[pan]"),
    _Rule(re.compile(rf"{_LETTER_B}[A-Za-z]{{4}}0[A-Za-z0-9]{{6}}{_LETTER_E}"), "[ifsc]"),
    # +91 / 0091 / (+91): any ten digits in any grouping, mobile or landline
    _Rule(re.compile(rf"{_INTL}{_S}?\d(?:{_S}?\d){{9}}{_E}"), "[phone]"),
    _Rule(_kw(_ACCOUNT_KW), "[account]", _labelled(9, 18)),
    _Rule(_kw(_PNR_KW), "[pnr]", _labelled(10, 10)),
    _Rule(_kw(_AADHAAR_KW), "[aadhaar]", _labelled(12, 12)),
    _Rule(_kw(_PHONE_KW, pre=r"91(?= )|0"), "[phone]", _labelled(10, 10, "6789")),
    # card-like: 13-19 digits, contiguous or in groups of four (Amex 4-6-5)
    _Rule(
        re.compile(
            rf"{_B}{_NOT_YEAR}(?:\d{{13,19}}|\d{{4}}(?:{_S}\d{{4}}){{3}}(?:{_S}\d{{1,3}})?|\d{{4}}{_S}\d{{6}}{_S}\d{{5}}){_E}"
        ),
        "[card]",
        _unless_amounts(_luhn_ok),
    ),
    _Rule(re.compile(rf"{_B}{_NOT_YEAR}\d{{4}}{_S}?\d{{4}}{_S}?\d{{4}}{_E}"), "[aadhaar]", _aadhaar),
    # mobile, bare or with 91 / 0: contiguous, or 5-5 / 3-3-4 / 4-3-3 with dots or hyphens; 5-5 split by a space only
    # with 91 / 0 in front ("65000 70000" is two amounts; a labelled one is caught above)
    _Rule(
        re.compile(
            rf"{_B}(?:(?:(?:91|0){_S}?)?"
            rf"(?:[6-9]\d{{9}}|[6-9]\d{{4}}{_H}\d{{5}}|[6-9]\d{{2}}{_H}\d{{3}}{_H}\d{{4}}|[6-9]\d{{3}}{_H}\d{{3}}{_H}\d{{3}})"
            rf"|(?:91|0){_S}?[6-9]\d{{4}} {{1,2}}\d{{5}}){_E}"
        ),
        "[phone]",
        _unless_after_marker,
    ),
    # PNR without a label: contiguous, or 3-3-4 / 3-7 with dots or hyphens, or 3-3-4 with spaces
    _Rule(
        re.compile(
            rf"{_B}(?:\d{{10}}|\d{{3}}{_H}\d{{3}}{_H}\d{{4}}|\d{{3}}{_H}\d{{7}}"
            rf"|{_NOT_YEAR}\d{{3}} {{1,2}}\d{{3}} {{1,2}}\d{{4}}){_E}"
        ),
        "[pnr]",
        _pnr,
    ),
    # landline with its STD code: 0 + 10 digits
    _Rule(
        re.compile(
            rf"{_B}0(?:\d{{2}}{_S}?\d{{4}}{_S}?\d{{4}}|\d{{3}}{_S}?\d{{3}}{_S}?\d{{4}}|\d{{4}}{_S}?\d{{3}}{_S}?\d{{3}}){_E}"
        ),
        "[phone]",
        _unless_after_marker,
    ),
    # anything else this long is an identifier, never an amount
    _Rule(re.compile(rf"{_B}\d{{11,}}{_E}"), "[id]", _unless_after_marker),
]


def redact(text: str) -> str:
    view = _view(text)
    spans: list[tuple[int, int, str]] = []
    for rule in _RULES:
        masked = False
        for m in rule.pattern.finditer(view):
            span = rule.span(m, view)
            if span is None:
                continue
            spans.append((*span, rule.placeholder))
            masked = True
        if masked:  # later rules must not match inside a redacted span; NUL is neither a digit nor a letter
            for start, end, _ in spans:
                view = view[:start] + "\0" * (end - start) + view[end:]
    if not spans:
        return text
    out, last = [], 0
    for start, end, placeholder in sorted(spans):
        out += [text[last:start], placeholder]
        last = end
    out.append(text[last:])
    return "".join(out)
