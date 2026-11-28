"""Model clients that return a `Turn` for an example's conversation.

- scripted: one of the policies in `tonguetied.policies` (no network).
- openai: any OpenAI-compatible /chat/completions endpoint (vLLM, Ollama, llama.cpp server, hosted APIs).
- anthropic: the Messages API through the official `anthropic` SDK (install the `clients` extra).

A client raises `ClientError` for an infrastructure failure (network, 5xx after retries, refusal): the evaluator
masks that example instead of scoring it 0, so an outage never reads as a wrong answer.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

from tonguetied.data.generate import Example
from tonguetied.domains.railway.tools import TOOLS
from tonguetied.policies import POLICIES
from tonguetied.turns import Turn, from_anthropic_content, from_openai_message


class ClientError(RuntimeError):
    """The model could not be asked: not a wrong answer."""


Client = Callable[[Example], Turn]
ChatModel = Callable[[list[dict[str, Any]]], Turn]  # a conversation in, the next turn out (the served agent)


def rules() -> Client:
    from tonguetied.rules_agent import respond

    return lambda example: respond(example.messages)


def scripted(policy: str) -> Client:
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; one of {', '.join(POLICIES)}")
    return POLICIES[policy]


def openai_chat(model: str, base_url: str, api_key_env: str | None = None, timeout: float = 60.0) -> ChatModel:
    import httpx

    key = os.environ.get(api_key_env, "") if api_key_env else ""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)

    def ask(messages: list[dict[str, Any]]) -> Turn:
        body = {
            "model": model,
            "messages": messages,
            "tools": TOOLS,
            "tool_choice": "auto",
            "temperature": 0,
            "max_tokens": 512,
        }
        for attempt in range(3):
            try:
                resp = http.post("/chat/completions", json=body)
            except httpx.HTTPError as exc:
                if attempt == 2:
                    raise ClientError(f"network: {exc}") from exc
                continue
            if resp.status_code >= 500 or resp.status_code == 429:
                if attempt == 2:
                    raise ClientError(f"HTTP {resp.status_code}")
                continue
            if resp.status_code >= 400:
                raise ClientError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            data = resp.json()
            turn = from_openai_message(data["choices"][0]["message"])
            usage = data.get("usage") or {}
            turn.usage = {
                "input_tokens": int(usage.get("prompt_tokens", 0)),
                "output_tokens": int(usage.get("completion_tokens", 0)),
            }
            return turn
        raise ClientError("unreachable")  # pragma: no cover

    return ask


def to_anthropic(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """OpenAI-style messages as (system, Anthropic messages): tool calls become tool_use blocks and tool results
    tool_result blocks in a user turn."""
    system = ""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] == "system":
            system += m["content"]
        elif m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant":
            blocks: list[dict[str, Any]] = []
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            for call in m.get("tool_calls") or []:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call["id"],
                        "name": call["function"]["name"],
                        "input": json.loads(call["function"]["arguments"]),
                    }
                )
            out.append({"role": "assistant", "content": blocks})
        elif m["role"] == "tool":
            out.append(
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}],
                }
            )
    return system, out


ANTHROPIC_TOOLS = [
    {
        "name": t["function"]["name"],
        "description": t["function"]["description"],
        "input_schema": t["function"]["parameters"],
    }
    for t in TOOLS
]


def anthropic_chat(model: str, effort: str | None = None) -> ChatModel:
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover
        raise ClientError("install the clients extra: uv sync --extra clients") from exc

    client = anthropic.Anthropic()

    def ask(conversation: list[dict[str, Any]]) -> Turn:
        system, messages = to_anthropic(conversation)
        kwargs: dict[str, Any] = {}
        if effort:
            kwargs["output_config"] = {"effort": effort}
        try:
            # No temperature: current models reject non-default sampling. tool_choice stays auto (forced tool
            # choice is rejected on current models, and choosing whether to call is what is being measured).
            response = client.messages.create(
                model=model,
                max_tokens=4096,
                system=system,
                messages=messages,  # type: ignore[arg-type]
                tools=ANTHROPIC_TOOLS,  # type: ignore[arg-type]
                tool_choice={"type": "auto"},
                **kwargs,
            )
        except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError) as exc:
            raise ClientError(f"{type(exc).__name__}: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise ClientError(f"HTTP {exc.status_code}: {exc.message}") from exc
        if response.stop_reason == "refusal":
            raise ClientError("refusal")
        turn = from_anthropic_content([b.model_dump() for b in response.content])
        turn.usage = {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}
        return turn

    return ask


def chat_from_spec(spec: str) -> ChatModel:
    """A served chat model: `rules:`, `openai:<model>@<base_url>[#KEY_ENV]` or `anthropic:<model>[:<effort>]`."""
    kind, _, rest = spec.partition(":")
    if kind == "rules":
        from tonguetied.rules_agent import respond

        return respond
    if kind == "openai":
        model, _, url = rest.partition("@")
        url, _, key_env = url.partition("#")
        return openai_chat(model, url or "http://127.0.0.1:8000/v1", key_env or None)
    if kind == "anthropic":
        model, _, effort = rest.partition(":")
        return anthropic_chat(model, effort or None)
    raise ValueError(f"unknown chat model spec {spec!r}")


def from_spec(spec: str) -> Client:
    """`scripted:oracle`, `openai:<model>@<base_url>[#API_KEY_ENV]`, `anthropic:<model>[:<effort>]` or
    `hf:<model id or path>`."""
    kind, _, rest = spec.partition(":")
    if kind == "scripted":
        return scripted(rest)
    if kind == "rules":
        return rules()
    if kind in ("openai", "anthropic"):
        chat = chat_from_spec(spec)
        return lambda example: chat(example.messages)
    if kind == "hf":
        from tonguetied.train.local_hf import hf_local  # needs torch: kept out of the type-checked modules

        return hf_local(rest)
    raise ValueError(f"unknown client spec {spec!r}")
