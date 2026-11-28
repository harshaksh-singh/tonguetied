"""The railway refund tools: JSON schemas the model sees, argument canonicalization, and execution.

`canonical_args` is the single definition of what a tool call means: the executor runs on canonical arguments and the
strict grader compares canonical arguments, so a call is correct exactly when the tool would do the same thing as the
reference call. Amount arguments go through the Indian-numeral normalizer ("₹4,500", "4.5k" and 4500 are one fare).
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from tonguetied.domains.railway import rules
from tonguetied.numerals import normalize_amount

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculate_refund",
            "description": (
                "Calculate the refund for cancelling a whole Indian Railways e-ticket. Call it only when you know "
                "the class, the ticket status, the total fare paid, the number of passengers and how many hours "
                "before the scheduled departure the ticket is being cancelled; otherwise ask the user."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "travel_class": {
                        "type": "string",
                        "enum": list(rules.TRAVEL_CLASSES),
                        "description": "1A first AC, EC executive chair car, 2A second AC, FC first class, 3A third "
                        "AC, 3E AC three economy, CC AC chair car, SL sleeper, 2S second sitting",
                    },
                    "ticket_status": {"type": "string", "enum": list(rules.TICKET_STATUSES)},
                    "total_fare": {"type": "integer", "description": "Total fare paid for all passengers, in rupees"},
                    "passengers": {"type": "integer", "minimum": 1, "maximum": 6},
                    "hours_before_departure": {
                        "type": "number",
                        "description": "Hours between now and the train's scheduled departure",
                    },
                    "quota": {"type": "string", "enum": list(rules.QUOTAS), "description": "GN general, TQ tatkal"},
                    "chart_prepared": {"type": "boolean", "description": "Has the reservation chart been prepared?"},
                },
                "required": ["travel_class", "ticket_status", "total_fare", "passengers", "hours_before_departure"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_rule",
            "description": "Look up a railway cancellation or refund rule to explain it to the user.",
            "parameters": {
                "type": "object",
                "properties": {"topic": {"type": "string", "enum": list(rules.RULE_TOPICS)}},
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_tdr_eligibility",
            "description": "Check whether a reason qualifies for filing a TDR (Ticket Deposit Receipt) refund claim.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string", "enum": list(rules.TDR_REASONS)}},
                "required": ["reason"],
            },
        },
    },
]

TOOL_NAMES = frozenset(t["function"]["name"] for t in TOOLS)

# Spellings a tool accepts for a class code, beyond the code itself in any case.
CLASS_ALIASES = {
    "1AC": "1A",
    "2AC": "2A",
    "3AC": "3A",
    "SLEEPER": "SL",
    "CHAIR CAR": "CC",
    "SECOND SITTING": "2S",
    "GENERAL": "2S",
    "3 ECONOMY": "3E",
}
STATUS_ALIASES = {"CONFIRMED": "CNF", "CONFIRM": "CNF", "WAITLIST": "WL", "WAITING": "WL"}
QUOTA_ALIASES = {"GENERAL": "GN", "TATKAL": "TQ", "TQ": "TQ", "GN": "GN"}


class ToolArgError(ValueError):
    pass


def _enum(value: object, allowed: tuple[str, ...], aliases: dict[str, str], name: str) -> str:
    if not isinstance(value, str):
        raise ToolArgError(f"{name} must be a string")
    key = " ".join(value.upper().replace("-", " ").split())
    key = aliases.get(key, key)
    if key not in allowed:
        raise ToolArgError(f"{name} must be one of {', '.join(allowed)}")
    return key


def _lower_enum(value: object, allowed: tuple[str, ...], name: str) -> str:
    if not isinstance(value, str) or value.strip() not in allowed:
        raise ToolArgError(f"{name} must be one of {', '.join(allowed)}")
    return value.strip()


def _whole_number(value: object, name: str) -> int:
    amount = normalize_amount(value)
    if amount is None or amount != amount.to_integral_value():
        raise ToolArgError(f"{name} must be a whole number")
    return int(amount)


def _hours(value: object) -> float:
    amount = normalize_amount(value)
    if amount is None:
        raise ToolArgError("hours_before_departure must be a number")
    return float(amount)


def _bool(value: object, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise ToolArgError(f"{name} must be true or false")


def canonical_args(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """The arguments as the tool interprets them; raises ToolArgError for a call the tool would reject."""
    if name not in TOOL_NAMES:
        raise ToolArgError(f"unknown tool {name!r}")
    schema = next(t["function"]["parameters"] for t in TOOLS if t["function"]["name"] == name)
    unknown = set(args) - set(schema["properties"])
    if unknown:
        raise ToolArgError(f"unknown argument(s): {', '.join(sorted(unknown))}")
    missing = [k for k in schema["required"] if k not in args]
    if missing:
        raise ToolArgError(f"missing argument(s): {', '.join(missing)}")
    if name == "explain_rule":
        topic = args["topic"].lower() if isinstance(args["topic"], str) else args["topic"]
        return {"topic": _lower_enum(topic, rules.RULE_TOPICS, "topic")}
    if name == "check_tdr_eligibility":
        reason = args["reason"].lower() if isinstance(args["reason"], str) else args["reason"]
        return {"reason": _lower_enum(reason, tuple(rules.TDR_REASONS), "reason")}
    out: dict[str, Any] = {
        "travel_class": _enum(args["travel_class"], rules.TRAVEL_CLASSES, CLASS_ALIASES, "travel_class"),
        "ticket_status": _enum(args["ticket_status"], rules.TICKET_STATUSES, STATUS_ALIASES, "ticket_status"),
        "total_fare": _whole_number(args["total_fare"], "total_fare"),
        "passengers": _whole_number(args["passengers"], "passengers"),
        "hours_before_departure": _hours(args["hours_before_departure"]),
        "quota": _enum(args.get("quota", "GN"), rules.QUOTAS, QUOTA_ALIASES, "quota"),
        "chart_prepared": _bool(args.get("chart_prepared", False), "chart_prepared"),
    }
    return out


def execute(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Run a tool call. Errors come back as {"error": ...} for the model to read, never as exceptions."""
    try:
        canon = canonical_args(name, args)
        if name == "calculate_refund":
            return rules.calculate_refund(**canon).as_dict()
        if name == "explain_rule":
            return rules.explain_rule(canon["topic"])
        return rules.check_tdr_eligibility(canon["reason"])
    except (ToolArgError, rules.RefundInputError) as exc:
        return {"error": str(exc)}


def same_call(name_a: str, args_a: dict[str, Any], name_b: str, args_b: dict[str, Any]) -> bool:
    """Do two calls mean the same thing to the tool?"""
    if name_a != name_b:
        return False
    try:
        a, b = canonical_args(name_a, args_a), canonical_args(name_b, args_b)
    except ToolArgError:
        return False
    if name_a == "calculate_refund":
        ha, hb = a.pop("hours_before_departure"), b.pop("hours_before_departure")
        if abs(Decimal(str(ha)) - Decimal(str(hb))) > Decimal("0.01"):
            return False
    return a == b
