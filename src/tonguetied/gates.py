"""The go/no-go gates from the project plan, computed from evaluation reports.

Gate 1 (end of week 3): is there a gap worth training on? The best small base model must trail the API baseline by
at least 8 points of strict pass rate on Hinglish call turns, or by at least 20 points on clarify turns (asking
instead of guessing), measured on at least 300 held-out turns. The grader-agreement and user checks of gate 1 are
reported separately (native review and the app's logs).

Gate 2 (end of week 5): did training close at least half of that gap, with a 95% interval on the trained model's
pass rate that sits above the base model's point estimate, without losing more than 2 points on English?
"""

from __future__ import annotations

from typing import Any


def _rate(report: dict[str, Any], group: str) -> float | None:
    row = report["groups"].get(group)
    return None if row is None else row["strict"]


def gate1(small: dict[str, Any], api: dict[str, Any], min_turns: int = 300) -> dict[str, Any]:
    n = small["groups"]["all"]["n"]
    call_gap = (_rate(api, "hi-Latn/call") or 0) - (_rate(small, "hi-Latn/call") or 0)
    clarify_gap = (_rate(api, "kind:clarify") or 0) - (_rate(small, "kind:clarify") or 0)
    checks = {
        "enough_turns": n >= min_turns,
        "gap": call_gap >= 0.08 or clarify_gap >= 0.20,
    }
    return {
        "go": all(checks.values()),
        "checks": checks,
        "hinglish_call_gap": round(call_gap, 4),
        "clarify_gap": round(clarify_gap, 4),
        "turns": n,
    }


def gate2(base: dict[str, Any], trained: dict[str, Any], api: dict[str, Any]) -> dict[str, Any]:
    group = "lang:hi-Latn"
    b, t, a = _rate(base, group) or 0, _rate(trained, group) or 0, _rate(api, group) or 0
    closed = (t - b) / (a - b) if a > b else None
    lo, _ = trained["groups"][group]["strict_ci95"]
    en_drop = (_rate(base, "lang:en") or 0) - (_rate(trained, "lang:en") or 0)
    checks = {
        "closed_half_the_gap": closed is not None and closed >= 0.5,
        "interval_above_base": lo > b,
        "english_kept": en_drop <= 0.02,
    }
    return {
        "go": all(checks.values()),
        "checks": checks,
        "gap_closed": None if closed is None else round(closed, 4),
        "english_drop": round(en_drop, 4),
    }
