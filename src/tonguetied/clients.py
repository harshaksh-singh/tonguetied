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
import time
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


RETRYABLE_STATUS = frozenset({408, 409, 429})  # and every 5xx


def _retry_after(resp: Any, cap: float) -> float | None:
    """Seconds from a numeric Retry-After header, if the server sent one."""
    try:
        return min(cap, max(0.0, float(resp.headers.get("retry-after", ""))))
    except ValueError:
        return None


def openai_chat(
    model: str,
    base_url: str,
    api_key_env: str | None = None,
    timeout: float = 60.0,
    *,
    attempts: int = 3,
    backoff: float = 1.0,
    max_backoff: float = 30.0,
    transport: Any = None,
    sleep: Callable[[float], None] = time.sleep,
) -> ChatModel:
    """Retries network errors, timeouts, 408/409/429 and 5xx with exponential backoff (or the server's numeric
    Retry-After); any other 4xx fails at once. `transport` and `sleep` are for tests."""
    import httpx

    key = os.environ.get(api_key_env, "") if api_key_env else ""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, transport=transport)
    no_key = f" (${api_key_env} is not set)" if api_key_env and not key else ""

    def ask(messages: list[dict[str, Any]]) -> Turn:
        body = {
            "model": model,
            "messages": messages,
            "tools": TOOLS,
            "tool_choice": "auto",
            "temperature": 0,
            "max_tokens": 512,
        }
        for attempt in range(attempts):
            last = attempt == attempts - 1
            wait = min(max_backoff, backoff * 2**attempt)
            try:
                resp = http.post("/chat/completions", json=body)
            except httpx.RequestError as exc:  # connect/read errors, timeouts, a body that will not decode
                if last:
                    raise ClientError(f"network ({type(exc).__name__}) after {attempts} attempts: {exc}") from exc
                sleep(wait)
                continue
            if resp.status_code >= 500 or resp.status_code in RETRYABLE_STATUS:
                if last:
                    raise ClientError(f"HTTP {resp.status_code} after {attempts} attempts: {resp.text[:200]}")
                retry_after = _retry_after(resp, max_backoff)
                sleep(wait if retry_after is None else retry_after)
                continue
            if resp.status_code >= 400:
                hint = no_key if resp.status_code in (401, 403) else ""
                raise ClientError(f"HTTP {resp.status_code}{hint}: {resp.text[:200]}")
            try:
                data = resp.json()
                choice = data["choices"][0]
                message = choice["message"]
                turn = from_openai_message(message)
            except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
                raise ClientError(f"bad response ({type(exc).__name__}): {resp.text[:200]}") from exc
            if message.get("refusal") or choice.get("finish_reason") == "content_filter":
                raise ClientError(f"refusal: {str(message.get('refusal') or 'content_filter')[:200]}")
            usage = data.get("usage") or {}
            turn.usage = {
                "input_tokens": int(usage.get("prompt_tokens") or 0),
                "output_tokens": int(usage.get("completion_tokens") or 0),
            }
            return turn
        raise ClientError(f"no attempts made (attempts={attempts})")

    return ask


def to_anthropic(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """OpenAI-style messages as (system, Anthropic messages): tool calls become tool_use blocks and tool results
    tool_result blocks in a user turn."""
    system = ""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] == "system":
            system += ("\n\n" if system else "") + m["content"]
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


def _block(b: Any) -> dict[str, Any]:
    return b if isinstance(b, dict) else b.model_dump()


def anthropic_chat(
    model: str,
    effort: str | None = None,
    *,
    client: Any = None,
    max_retries: int = 4,
    timeout: float | None = None,
) -> ChatModel:
    """The SDK retries connection errors, timeouts, 408/409/429 and 5xx with backoff and Retry-After; anything still
    failing, any other 4xx and a refusal become `ClientError`. `timeout` (seconds per request) defaults to the SDK's.
    `client` is for tests."""
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover
        raise ClientError("install the clients extra: uv sync --extra clients") from exc

    options: dict[str, Any] = {"max_retries": max_retries}
    if timeout is not None:
        options["timeout"] = timeout
    sdk: Any = client if client is not None else anthropic.Anthropic(**options)

    def ask(conversation: list[dict[str, Any]]) -> Turn:
        system, messages = to_anthropic(conversation)
        kwargs: dict[str, Any] = {}
        if effort:
            kwargs["output_config"] = {"effort": effort}
        try:
            # No temperature: current models reject non-default sampling. tool_choice stays auto (forced tool
            # choice is rejected on current models, and choosing whether to call is what is being measured).
            response = sdk.messages.create(
                model=model,
                max_tokens=4096,
                system=system,
                messages=messages,
                tools=ANTHROPIC_TOOLS,
                tool_choice={"type": "auto"},
                **kwargs,
            )
        except anthropic.APIStatusError as exc:
            raise ClientError(f"HTTP {exc.status_code} ({type(exc).__name__}): {exc.message}") from exc
        except anthropic.APIConnectionError as exc:  # includes APITimeoutError
            raise ClientError(f"network ({type(exc).__name__}): {exc}") from exc
        except anthropic.AnthropicError as exc:  # missing credentials, an unparseable response
            raise ClientError(f"{type(exc).__name__}: {exc}") from exc
        if response.stop_reason == "refusal":
            raise ClientError("refusal")
        turn = from_anthropic_content([_block(b) for b in response.content])
        usage = response.usage
        turn.usage = {
            "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
            "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
        }
        return turn

    return ask


def chat_from_spec(
    spec: str, *, timeout: float | None = None, attempts: int | None = None, max_backoff: float | None = None
) -> ChatModel:
    """A served chat model: `rules:`, `openai:<model>@<base_url>[#KEY_ENV]` or `anthropic:<model>[:<effort>]`.

    `timeout` (seconds per request), `attempts` (tries per call, retries included) and `max_backoff` (seconds, the
    OpenAI-compatible client's longest wait between tries) default to each client's eval settings; the served agent
    passes a tighter budget so a turn ends well before the page stops waiting.
    """
    kind, _, rest = spec.partition(":")
    if attempts is not None and attempts < 1:
        raise ValueError("attempts must be >= 1")
    if kind == "rules":
        from tonguetied.rules_agent import respond

        return respond
    if kind == "openai":
        model, _, url = rest.partition("@")
        url, _, key_env = url.partition("#")
        kw: dict[str, Any] = {}
        if timeout is not None:
            kw["timeout"] = timeout
        if attempts is not None:
            kw["attempts"] = attempts
        if max_backoff is not None:
            kw["max_backoff"] = max_backoff
        return openai_chat(model, url or "http://127.0.0.1:8000/v1", key_env or None, **kw)
    if kind == "anthropic":
        model, _, effort = rest.partition(":")
        retries = {} if attempts is None else {"max_retries": attempts - 1}
        return anthropic_chat(model, effort or None, timeout=timeout, **retries)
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
