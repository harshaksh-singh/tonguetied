"""The served agent: a hand-written loop over a router of chat models.

The router asks the primary model (the small trained model, or the rules agent locally) and falls back to the
secondary (an API model) when the primary fails to answer or writes a call the tool would reject. Each assistant
reply is checked online with the same rules as the strict grader, without a reference answer: is it in the user's
language, and does it claim an amount no tool result in this turn (or the user) backs?
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from tonguetied.clients import ChatModel, ClientError
from tonguetied.domains.railway import tools
from tonguetied.language import Lang, conversation_lang, reply_matches
from tonguetied.numerals import amounts_in
from tonguetied.prompting import system_message, tool_call_message, tool_result_message
from tonguetied.turns import Turn

MAX_STEPS = 3

SORRY: dict[Lang, str] = {
    "en": "Sorry, I could not work that out. Please try again in a moment.",
    "hi-Latn": "Maaf kijiye, abhi yeh calculate nahi ho paaya. Thodi der mein dobara try kijiye.",
    "hi-Deva": "माफ़ कीजिए, अभी यह हिसाब नहीं हो पाया। थोड़ी देर में फिर कोशिश कीजिए।",
}

FLAGS = ("language_mismatch", "unbacked_amount", "model_unavailable", "step_limit", "turn_deadline")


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
    cost_usd: float  # every call this step made: the rejected primary turn plus the fallback's
    primary_turn: Turn | None = None  # the primary's rejected turn, when the step fell back after one

    @property
    def usage(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in (self.primary_turn, self.turn):
            for k, v in (t.usage if t else {}).items():
                out[k] = out.get(k, 0) + v
        return out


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
    def usage(self) -> dict[str, int]:
        """Token counts summed over every model call, rejected primary turns included."""
        out: dict[str, int] = {}
        for s in self.steps:
            for k, v in s.usage.items():
                out[k] = out.get(k, 0) + v
        return out

    @property
    def fell_back(self) -> bool:
        return any(s.fell_back for s in self.steps)

    @property
    def model(self) -> str:
        return ",".join(dict.fromkeys(s.model for s in self.steps)) or "none"


class ModelsUnavailable(ClientError):
    """Neither model answered. `spent` is the primary's rejected turn, when it made one, so its cost is kept."""

    def __init__(self, message: str, spent: Step | None = None) -> None:
        super().__init__(message)
        self.spent = spent


class TurnDeadline(ClientError):
    """The turn's time ran out before the next model call could start."""


# --- what the user may see ------------------------------------------------------------------------------------------

_TAGS = "think|tool_call|tool_response"
_CLOSED = re.compile(rf"<({_TAGS})>.*?</\1>", re.S | re.I)
_OPEN = re.compile(rf"<(?:{_TAGS})>", re.I)
_STRAY_CLOSE = re.compile(rf"</(?:{_TAGS})>", re.I)
_EMPTY_FENCE = re.compile(r"```[A-Za-z]*\s*```")
_DECODER = json.JSONDecoder()


def _strip_json(text: str) -> str:
    """Drop every JSON object (or list of objects) in `text`: a tool call or tool result written as prose."""
    out: list[str] = []
    i = 0
    while i < len(text):
        if text[i] in "{[":
            try:
                obj, end = _DECODER.raw_decode(text, i)
            except ValueError:
                obj, end = None, i
            if (isinstance(obj, dict) and obj) or (isinstance(obj, list) and any(isinstance(x, dict) for x in obj)):
                i = end
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


def clean_reply(text: str) -> str:
    """The text with reasoning, tool-call markup and raw JSON removed; empty when nothing user-facing is left."""
    text = _CLOSED.sub("", text)
    _, closed, after = text.rpartition("</think>")
    if closed:  # Qwen3 opens <think> in the chat template, so only the close tag is generated
        text = after
    if opened := _OPEN.search(text):  # unclosed (cut off at max_tokens): everything after it is markup
        text = text[: opened.start()]
    text = _EMPTY_FENCE.sub("", _strip_json(_STRAY_CLOSE.sub("", text)))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# --- routing --------------------------------------------------------------------------------------------------------


def _valid(turn: Turn) -> bool:
    """Would the tool accept every call, or is there a user-facing answer? Tools are pure, so running one is a check."""
    for call in turn.tool_calls:
        if call.arguments is None or "error" in tools.execute(call.name, call.arguments):
            return False
    return bool(turn.tool_calls or clean_reply(turn.content))


def _ask(model: Model, messages: list[dict[str, Any]]) -> Turn:
    try:
        return model.chat(messages)
    except ClientError:
        raise
    except Exception as exc:  # a malformed provider response must not take the service down: treat as unavailable
        raise ClientError(f"{model.name}: {type(exc).__name__}: {exc}") from exc


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise TurnDeadline("the turn's time ran out")


class Router:
    def __init__(self, primary: Model, fallback: Model | None = None) -> None:
        self.primary, self.fallback = primary, fallback

    def next_turn(self, messages: list[dict[str, Any]], deadline: float | None = None) -> Step:
        """The next step. `deadline` (a time.monotonic() value): no model call starts after it."""
        rejected: Turn | None = None
        _check(deadline)
        try:
            turn = _ask(self.primary, messages)
        except ClientError:
            if self.fallback is None:
                raise
        else:
            if _valid(turn) or self.fallback is None:
                return Step(self.primary.name, False, turn, self.primary.cost(turn))
            rejected = turn
        primary_cost = self.primary.cost(rejected) if rejected else 0.0
        try:
            _check(deadline)
            turn = _ask(self.fallback, messages)
        except ClientError as exc:
            spent = Step(self.primary.name, True, rejected, primary_cost) if rejected else None
            raise ModelsUnavailable(str(exc), spent) from exc
        return Step(self.fallback.name, True, turn, primary_cost + self.fallback.cost(turn), rejected)


# --- the loop -------------------------------------------------------------------------------------------------------


def _numbers(value: Any) -> set[Decimal]:
    """Amounts a tool result states: numbers anywhere in it, and amounts inside its rule texts."""
    if isinstance(value, bool):
        return set()
    if isinstance(value, int | float):
        return {Decimal(str(value))}
    if isinstance(value, str):
        return amounts_in(value)
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list | tuple):
        return set().union(*(_numbers(v) for v in value))
    return set()


def run_turn(router: Router, history: list[dict[str, Any]], user_text: str, deadline: float | None = None) -> Reply:
    """Answer one user message given the (redacted) history. Past `deadline` (time.monotonic()) no model call starts
    and the reply is the "sorry" text, flagged turn_deadline; a call already running is bounded by its own timeout."""
    start = time.perf_counter()
    messages = [system_message(), *history, {"role": "user", "content": user_text}]
    # a bare clarify answer ("3AC", "2") keeps the language of the last user message that has one
    lang = conversation_lang(messages)
    reply = Reply(text="", lang=lang, flags=dict.fromkeys(FLAGS, False))
    tool_amounts: set[Decimal] = set()
    for step_no in range(MAX_STEPS):
        try:
            step = router.next_turn(messages, deadline)
        except ClientError as exc:
            if isinstance(exc, ModelsUnavailable) and exc.spent:
                reply.steps.append(exc.spent)
            reply.text = SORRY[lang]
            reply.flags["model_unavailable"] = True
            reply.flags["turn_deadline"] = isinstance(exc, TurnDeadline) or isinstance(exc.__cause__, TurnDeadline)
            break
        reply.steps.append(step)
        turn = step.turn
        if not turn.tool_calls:
            reply.text = clean_reply(turn.content) or SORRY[lang]
            break
        for i, call in enumerate(turn.tool_calls):
            call_id = f"call_{step_no}_{i}"
            args = call.arguments or {}
            result = tools.execute(call.name, args)
            reply.tool_calls.append({"name": call.name, "arguments": args, "result": result})
            tool_amounts |= _numbers(result)
            messages += [tool_call_message(call.name, args, call_id), tool_result_message(result, call_id)]
    else:
        reply.text = SORRY[lang]
        reply.flags["step_limit"] = True
    # As the strict grader: an amount any user message gave is the user's own, not a claim.
    user_amounts = amounts_in(user_text).union(
        *(amounts_in(m["content"]) for m in history if m.get("role") == "user" and isinstance(m.get("content"), str))
    )
    reply.flags["language_mismatch"] = not reply_matches(lang, reply.text)
    reply.flags["unbacked_amount"] = any(
        a not in tool_amounts and a not in user_amounts and a >= 20 for a in amounts_in(reply.text)
    )
    reply.latency_ms = int((time.perf_counter() - start) * 1000)
    return reply
