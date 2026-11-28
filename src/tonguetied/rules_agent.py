"""A rules baseline: regex slot filling over the user's text, no model.

It answers the reviewer's first question ("would a parser do?") with a number, and it is the app's model-free mode
for local demos. It reads the last user message only, finds the class, status, quota, passengers, time and fare,
then calls calculate_refund, asks for the first missing detail, or routes a policy question to explain_rule /
check_tdr_eligibility. It replies in the language of the last user message that shows one, so a bare "3AC" answer
after a Hinglish turn still gets Hinglish. After a tool result it states the refund. Its known blind spots are the
point of comparison: no paraphrase understanding beyond its keyword lists, and the largest remaining amount is
taken as the fare.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import Any

from tonguetied.data.surfaces import CLASS_SURFACES
from tonguetied.language import Lang, conversation_lang
from tonguetied.numerals import find_amounts, parse_amount
from tonguetied.policies import CLARIFY_TEXT, answer_text
from tonguetied.turns import ToolCall, Turn

_CLASS_PATTERNS: list[tuple[re.Pattern[str], str]] = sorted(
    (
        (re.compile(r"(?<![\wऀ-ॿ])" + re.escape(text) + r"(?![\wऀ-ॿ])", re.I), code)
        for by_code in CLASS_SURFACES.values()
        for code, texts in by_code.items()
        for text in texts
    ),
    key=lambda pc: -len(pc[0].pattern),
)
_STATUS = [
    (re.compile(r"\bRAC\b|आरएसी", re.I), "RAC"),
    (re.compile(r"\bwait(?:ing|list(?:ed)?)?\b|\bWL\b|वेटिंग", re.I), "WL"),
    (re.compile(r"\bconfirm(?:ed)?\b|\bCNF\b|कन्फर्म|कंफर्म", re.I), "CNF"),
]
_TATKAL = re.compile(r"tatkal|तत्काल", re.I)
_HOUR_UNIT = re.compile(r"\b(ghante|ghanta|hours?)\b|घंटे", re.I)
_DAY_UNIT = re.compile(r"\b(din|days?)\b|दिन", re.I)
_FRACTION_DAYS = [
    (re.compile(r"dedh din|डेढ़ दिन|a day and a half", re.I), 36.0),
    (re.compile(r"dhai din|ढाई दिन|two and a half days", re.I), 60.0),
]
_ONE_PAX = re.compile(
    r"just me|one passenger|single (?:passenger|ticket)|sirf main|ek hi passenger|सिर्फ़ मैं|एक ही यात्री|सिंगल टिकट", re.I
)
_PAX_UNIT = re.compile(r"\b(log|logon|passengers?|people|of us)\b|लोग|यात्रियों", re.I)
_WL_NUMBER = re.compile(r"\bWL\s*(\d+)", re.I)

_TDR_REASONS = [
    (re.compile(r"late|लेट", re.I), "train_late_over_3h"),
    (re.compile(r"\bAC\b.*(kharab|broken|खराब)|(kharab|broken|खराब).*\bAC\b", re.I), "ac_failure"),
    (re.compile(r"chhoot|missed|छूट", re.I), "missed_train"),
    (re.compile(r"terminat|टर्मिनेट", re.I), "train_terminated_short"),
    (re.compile(r"divert|डायवर्ट", re.I), "train_diverted"),
    (re.compile(r"plan|प्लान", re.I), "changed_plans"),
    (re.compile(r"bitha|put in|बैठा", re.I), "lower_class_travel"),
]
_TOPICS = [
    (re.compile(r"chart|चार्ट", re.I), "chart"),
    (re.compile(r"\bTDR\b", re.I), "tdr"),
    (re.compile(r"tatkal|तत्काल", re.I), "tatkal"),
    (re.compile(r"\bRAC\b|आरएसी", re.I), "rac"),
    (re.compile(r"wait|वेटिंग", re.I), "waitlist"),
    (re.compile(r"kitne (?:time|ghante)|how early|charges change|कितने (?:समय|घंटे)", re.I), "cancellation_windows"),
]


def _number_before(text: str, unit_start: int) -> tuple[Decimal | None, int]:
    """The number written just before a unit word ("30 ghante", "teen din"): (value, start of the number)."""
    words = list(re.finditer(r"[^\s,]+", text[:unit_start]))
    for take in (2, 1):
        if len(words) >= take:
            start = words[-take].start()
            value = parse_amount(text[start:unit_start].strip())
            if value is not None:
                return value, start
    return None, unit_start


def extract(text: str) -> dict[str, Any]:
    """The slots this text gives, and the spans of numbers that are not the fare."""
    slots: dict[str, Any] = {}
    used: list[tuple[int, int]] = []
    for pattern, code in _CLASS_PATTERNS:
        if m := pattern.search(text):
            slots["travel_class"] = code
            used.append(m.span())
            break
    for pattern, status in _STATUS:
        if pattern.search(text):
            slots["ticket_status"] = status
            break
    if m := _WL_NUMBER.search(text):
        used.append(m.span())
    if _TATKAL.search(text):
        slots["quota"] = "TQ"
    for pattern, hours in _FRACTION_DAYS:
        if m := pattern.search(text):
            slots["hours_before_departure"] = hours
            used.append(m.span())
    if "hours_before_departure" not in slots:
        for unit, scale in ((_HOUR_UNIT, 1), (_DAY_UNIT, 24)):
            for m in unit.finditer(text):
                value, start = _number_before(text, m.start())
                if value is not None:
                    slots["hours_before_departure"] = float(value) * scale
                    used.append((start, m.end()))
                    break
            if "hours_before_departure" in slots:
                break
    if _ONE_PAX.search(text):
        slots["passengers"] = 1
    else:
        for m in _PAX_UNIT.finditer(text):
            value, start = _number_before(text, m.start())
            if value is not None and 1 <= value <= 6:
                slots["passengers"] = int(value)
                used.append((start, m.end()))
                break
    candidates = [
        a
        for a in find_amounts(text)
        if not any(a.start < e and s < a.end for s, e in used) and a.is_integral and a.value >= 20
    ]
    if candidates:
        slots["total_fare"] = int(max(a.value for a in candidates))
    return slots


REQUIRED = ("travel_class", "ticket_status", "total_fare", "hours_before_departure")


def _policy_question(text: str, slots: dict[str, Any]) -> ToolCall | None:
    if "total_fare" in slots and "travel_class" in slots:
        return None
    if re.search(r"\bTDR\b", text, re.I):
        for pattern, reason in _TDR_REASONS:
            if pattern.search(text):
                return ToolCall(name="check_tdr_eligibility", arguments={"reason": reason})
    for pattern, topic in _TOPICS:
        if pattern.search(text):
            return ToolCall(name="explain_rule", arguments={"topic": topic})
    return None


def respond(messages: list[dict[str, Any]]) -> Turn:
    last = messages[-1]
    user_text = next(m["content"] for m in reversed(messages) if m["role"] == "user")
    # a bare clarify answer ("3AC", "4500") keeps the language of the last user message that has one
    lang: Lang = conversation_lang(messages)
    if last["role"] == "tool":
        result = json.loads(last["content"])
        if "refund" in result:
            return Turn(content=answer_text(lang, result["refund"], result["deduction"]))
        if "rule" in result:
            return Turn(content=str(result["rule"]))
        return Turn(content=str(result.get("note") or result.get("error") or ""))
    slots = extract(user_text)
    question = _policy_question(user_text, slots)
    if question is not None:
        return Turn(tool_calls=[question])
    slots.setdefault("passengers", 1)
    missing = [k for k in REQUIRED if k not in slots]
    if missing:
        return Turn(content=CLARIFY_TEXT[missing[0]][lang])
    return Turn(tool_calls=[ToolCall(name="calculate_refund", arguments=slots)])
