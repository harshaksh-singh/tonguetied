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


def _text_of(content: Any) -> str:
    """Message content as text: some servers send a list of parts instead of a string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text") or "" for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


_THINK = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text: str) -> str:
    """Drop reasoning: closed <think> blocks, everything up to an orphan </think> (templates that open the block in
    the prompt) and an unclosed <think> to the end (a completion cut off mid-thought)."""
    text = _THINK.sub("", text)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    return text


def from_openai_message(message: dict[str, Any]) -> Turn:
    calls = []
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        args, raw = _parse_args(fn.get("arguments", "{}"))
        calls.append(ToolCall(name=str(fn.get("name") or ""), arguments=args, raw_arguments=raw))
    content = _text_of(message.get("content"))
    if "think>" in content:  # a reasoning model served without a reasoning parser leaves its <think> block here
        content = strip_think(content).strip()
    return Turn(content=content, tool_calls=calls)


def from_anthropic_content(blocks: list[dict[str, Any]]) -> Turn:
    """Text and tool_use blocks; thinking, redacted_thinking and server-tool blocks are not part of the reply."""
    text = "".join(b.get("text") or "" for b in blocks if b.get("type") == "text")
    calls = []
    for b in blocks:
        if b.get("type") == "tool_use":
            args, raw = _parse_args(b.get("input", {}))
            calls.append(ToolCall(name=str(b.get("name") or ""), arguments=args, raw_arguments=raw))
    return Turn(content=text, tool_calls=calls)


# An unclosed tag at the end still counts, as in vLLM's hermes parser, so a local run parses what serving would.
_TOOL_TAG = re.compile(r"<tool_call>(.*?)</tool_call>|<tool_call>(.*)\Z", re.S)


def from_text(text: str) -> Turn:
    """Raw completion text from a chat-templated local model."""
    text = strip_think(text)
    calls = []
    for closed, unclosed in _TOOL_TAG.findall(text):
        body = (closed or unclosed).strip()
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            calls.append(ToolCall(name="", arguments=None, raw_arguments=body))
            continue
        if not isinstance(obj, dict):
            calls.append(ToolCall(name="", arguments=None, raw_arguments=body))
            continue
        args, raw = _parse_args(obj.get("arguments", obj.get("parameters", {})))
        calls.append(ToolCall(name=str(obj.get("name") or ""), arguments=args, raw_arguments=raw))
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
