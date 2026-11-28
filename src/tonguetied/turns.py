"""A model's next turn, whatever produced it: an OpenAI-style message, an Anthropic message, or raw text from a local
model using Hermes/Qwen-style <tool_call> tags."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] | None  # None when the arguments were not valid JSON
    raw_arguments: str = ""


class Turn(BaseModel):
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: dict[str, int] = Field(default_factory=dict)  # token counts, when the provider reports them


def _parse_args(raw: Any) -> tuple[dict[str, Any] | None, str]:
    if isinstance(raw, dict):
        return raw, json.dumps(raw, ensure_ascii=False)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None, raw
        return (parsed if isinstance(parsed, dict) else None), raw
    return None, str(raw)


def from_openai_message(message: dict[str, Any]) -> Turn:
    calls = []
    for call in message.get("tool_calls") or []:
        fn = call.get("function", {})
        args, raw = _parse_args(fn.get("arguments", "{}"))
        calls.append(ToolCall(name=fn.get("name", ""), arguments=args, raw_arguments=raw))
    return Turn(content=message.get("content") or "", tool_calls=calls)


def from_anthropic_content(blocks: list[dict[str, Any]]) -> Turn:
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    calls = [
        ToolCall(name=b["name"], arguments=b.get("input") or {}, raw_arguments=json.dumps(b.get("input") or {}))
        for b in blocks
        if b.get("type") == "tool_use"
    ]
    return Turn(content=text, tool_calls=calls)


_TOOL_TAG = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)


def from_text(text: str) -> Turn:
    """Raw completion text from a chat-templated local model."""
    text = _THINK.sub("", text)
    calls = []
    for body in _TOOL_TAG.findall(text):
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            calls.append(ToolCall(name="", arguments=None, raw_arguments=body))
            continue
        if not isinstance(obj, dict):
            calls.append(ToolCall(name="", arguments=None, raw_arguments=body))
            continue
        args, raw = _parse_args(obj.get("arguments", obj.get("parameters", {})))
        calls.append(ToolCall(name=str(obj.get("name", "")), arguments=args, raw_arguments=raw))
    content = _TOOL_TAG.sub("", text).strip()
    return Turn(content=content, tool_calls=calls)


def to_text(turn: Turn) -> str:
    """The Hermes/Qwen-style text a local model would write for `turn` (for SFT targets)."""
    parts = [turn.content] if turn.content else []
    for call in turn.tool_calls:
        parts.append(
            "<tool_call>\n"
            + json.dumps({"name": call.name, "arguments": call.arguments}, ensure_ascii=False)
            + "\n</tool_call>"
        )
    return "\n".join(parts)
