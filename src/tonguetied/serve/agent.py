"""The served agent: a hand-written loop over a router of chat models.

The router asks the primary model (the small trained model, or the rules agent locally) and falls back to the
secondary (an API model) when the primary fails to answer or writes a call the tool would reject. Each assistant
reply is checked online with the same rules as the strict grader, without a reference answer: is it in the user's
language, and does it claim an amount no tool result in this turn backs?
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from tonguetied.clients import ChatModel, ClientError
from tonguetied.domains.railway import tools
from tonguetied.language import Lang, detect, reply_matches
from tonguetied.numerals import amounts_in
from tonguetied.prompting import system_message, tool_call_message, tool_result_message
from tonguetied.turns import Turn

MAX_STEPS = 3

SORRY: dict[Lang, str] = {
    "en": "Sorry, I could not work that out. Please try again in a moment.",
    "hi-Latn": "Maaf kijiye, abhi yeh calculate nahi ho paaya. Thodi der mein dobara try kijiye.",
    "hi-Deva": "माफ़ कीजिए, अभी यह हिसाब नहीं हो पाया। थोड़ी देर में फिर कोशिश कीजिए।",
}


@dataclass
class Model:
    name: str
    chat: ChatModel
    price_per_mtok: tuple[float, float] = (0.0, 0.0)  # (input, output) USD per million tokens

    def cost(self, turn: Turn) -> float:
        i, o = self.price_per_mtok
        return (turn.usage.get("input_tokens", 0) * i + turn.usage.get("output_tokens", 0) * o) / 1_000_000


@dataclass
class Step:
    model: str
    fell_back: bool
    turn: Turn
    cost_usd: float


@dataclass
class Reply:
    text: str
    lang: Lang
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    latency_ms: int = 0
    flags: dict[str, bool] = field(default_factory=dict)

    @property
    def cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.steps)

    @property
    def fell_back(self) -> bool:
        return any(s.fell_back for s in self.steps)

    @property
    def model(self) -> str:
        return ",".join(dict.fromkeys(s.model for s in self.steps)) or "none"


def _valid(turn: Turn) -> bool:
    for call in turn.tool_calls:
        if call.arguments is None:
            return False
        try:
            tools.canonical_args(call.name, call.arguments)
        except tools.ToolArgError:
            return False
    return bool(turn.tool_calls or turn.content.strip())


class Router:
    def __init__(self, primary: Model, fallback: Model | None = None) -> None:
        self.primary, self.fallback = primary, fallback

    def next_turn(self, messages: list[dict[str, Any]]) -> Step:
        try:
            turn = self.primary.chat(messages)
            if _valid(turn) or self.fallback is None:
                return Step(self.primary.name, False, turn, self.primary.cost(turn))
            primary_cost = self.primary.cost(turn)
        except ClientError:
            if self.fallback is None:
                raise
            primary_cost = 0.0
        assert self.fallback is not None
        turn = self.fallback.chat(messages)
        return Step(self.fallback.name, True, turn, primary_cost + self.fallback.cost(turn))


def run_turn(router: Router, history: list[dict[str, Any]], user_text: str) -> Reply:
    """Answer one user message given the (redacted) history."""
    start = time.perf_counter()
    lang = detect(user_text)
    messages = [system_message(), *history, {"role": "user", "content": user_text}]
    reply = Reply(text="", lang=lang)
    tool_amounts: set[Decimal] = set()
    for step_no in range(MAX_STEPS):
        try:
            step = router.next_turn(messages)
        except ClientError:
            reply.text = SORRY[lang]
            reply.flags["model_unavailable"] = True
            break
        reply.steps.append(step)
        turn = step.turn
        if not turn.tool_calls:
            reply.text = turn.content.strip() or SORRY[lang]
            break
        for i, call in enumerate(turn.tool_calls):
            call_id = f"call_{step_no}_{i}"
            args = call.arguments or {}
            result = tools.execute(call.name, args)
            reply.tool_calls.append({"name": call.name, "arguments": args, "result": result})
            for value in result.values():  # amounts the tool stated, as numbers or inside rule texts
                if isinstance(value, int) and not isinstance(value, bool):
                    tool_amounts.add(Decimal(value))
                elif isinstance(value, str):
                    tool_amounts |= amounts_in(value)
            messages += [tool_call_message(call.name, args, call_id), tool_result_message(result, call_id)]
    else:
        reply.text = SORRY[lang]
        reply.flags["step_limit"] = True
    user_amounts = amounts_in(user_text)
    stated = amounts_in(reply.text)
    reply.flags["language_mismatch"] = not reply_matches(lang, reply.text)
    reply.flags["unbacked_amount"] = any(
        a not in tool_amounts and a not in user_amounts and a >= 20 for a in stated
    ) and not reply.flags.get("model_unavailable", False)
    reply.latency_ms = int((time.perf_counter() - start) * 1000)
    return reply
