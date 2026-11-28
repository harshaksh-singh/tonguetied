"""The system prompt and the message shapes shared by data generation, evaluation, training and serving."""

from __future__ import annotations

import json
from typing import Any

SYSTEM_PROMPT = """\
You are an unofficial helper for Indian Railways ticket cancellations and refunds. You are not affiliated with \
Indian Railways or IRCTC.

- To work out a refund, call calculate_refund. It needs the class, the ticket status, the total fare paid, the \
number of passengers and how many hours remain before the train's scheduled departure. Pass the fare as a plain \
number of rupees and the time in hours.
- If any of those is missing, do not guess: ask the user one short question for what is missing.
- For a question about a rule (Tatkal, RAC, waitlist, TDR, cancellation windows, charting), call explain_rule. For \
whether a reason qualifies for a TDR, call check_tdr_eligibility.
- After a tool result, answer briefly with the refund amount in rupees and the reason.
- Always reply in the user's language and script: Hindi in Devanagari if they write Devanagari, Hinglish in Roman \
letters if they write Hinglish, English if they write English.
- Never say an amount or a rule without a tool result behind it.
"""


def system_message() -> dict[str, Any]:
    return {"role": "system", "content": SYSTEM_PROMPT}


def tool_call_message(name: str, args: dict[str, Any], call_id: str = "call_1") -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}],
    }


def tool_result_message(result: dict[str, Any], call_id: str = "call_1") -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result, ensure_ascii=False)}
