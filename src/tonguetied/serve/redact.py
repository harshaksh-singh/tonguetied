"""PII redaction applied before anything is stored or sent to tracing.

The workflow never needs an identifier, so redaction can be aggressive: Aadhaar-like 12-digit numbers, PNRs
(10 digits), Indian mobile numbers, emails and card-like digit runs are replaced with a typed placeholder. Amounts
survive: they have at most 9 digits once grouping is removed, and the refund depends on them.
"""

from __future__ import annotations

import re

_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email]"),
    (re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"), "[card]"),
    (re.compile(r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)"), "[aadhaar]"),
    (re.compile(r"(?<!\d)(?<!\d,)(?:\+91[ -]?|0)?[6-9]\d{9}(?!\d|,\d)"), "[phone]"),
    (re.compile(r"(?<!\d)(?<!\d,)\d{10}(?!\d|,\d)"), "[pnr]"),
]
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def redact(text: str) -> str:
    out = text.translate(_DEVANAGARI_DIGITS) if any("०" <= c <= "९" for c in text) else text
    for pattern, placeholder in _RULES:
        out = pattern.sub(placeholder, out)
    if out == text.translate(_DEVANAGARI_DIGITS):
        return text  # nothing redacted: keep the user's own digits
    return out
