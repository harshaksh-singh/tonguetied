"""Model clients, turn parsing and the eval harness, with no network: httpx MockTransport for the OpenAI-compatible
client, a fake (and a MockTransport-backed real SDK) for the Anthropic client."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import httpx2
import pytest

from tonguetied import clients
from tonguetied.clients import ClientError, anthropic_chat, chat_from_spec, openai_chat, to_anthropic
from tonguetied.data.generate import by_split
from tonguetied.evaluate import _load_run, render_markdown, run_model, score, wilson
from tonguetied.policies import oracle
from tonguetied.turns import from_anthropic_content, from_openai_message, from_text, strip_think

TEST = by_split()["test"]
ARGS = {"travel_class": "3A", "ticket_status": "confirmed", "total_fare": 4500, "passengers": 1}
MSGS = [{"role": "user", "content": "3AC ka ticket cancel karna hai"}]


def ok_body(**message: Any) -> dict[str, Any]:
    msg = {"role": "assistant", "content": None, **message}
    return {
        "choices": [{"message": msg, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
    }


def call_body() -> dict[str, Any]:
    fn = {"name": "calculate_refund", "arguments": json.dumps(ARGS)}
    return ok_body(tool_calls=[{"id": "c1", "type": "function", "function": fn}])


class Server:
    """Answers each request with the next scripted response (an int status, a dict 200 body or an exception)."""

    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, Exception):
            raise step
        if isinstance(step, httpx.Response):
            return step
        if isinstance(step, int):
            return httpx.Response(step, text=f"error {step} body")
        return httpx.Response(200, json=step)


def make(server: Server, **kw: Any) -> tuple[Any, list[float]]:
    sleeps: list[float] = []
    chat = openai_chat("m", "http://127.0.0.1:9/v1/", transport=httpx.MockTransport(server), sleep=sleeps.append, **kw)
    return chat, sleeps


# --- OpenAI-compatible client ---------------------------------------------------------------------------------------


def test_openai_success_parses_call_records_usage_and_sends_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TT_TEST_KEY", "sekret")
    server = Server(call_body())
    chat, sleeps = make(server, api_key_env="TT_TEST_KEY")
    turn = chat(MSGS)
    assert turn.tool_calls[0].name == "calculate_refund" and turn.tool_calls[0].arguments == ARGS
    assert turn.usage == {"input_tokens": 11, "output_tokens": 7}
    (req,) = server.requests
    assert req.url.path == "/v1/chat/completions" and req.headers["authorization"] == "Bearer sekret"
    sent = json.loads(req.content)
    assert sent["model"] == "m" and sent["messages"] == MSGS and sent["tools"] and sent["temperature"] == 0
    assert sleeps == []


def test_openai_retries_429_and_5xx_with_exponential_backoff() -> None:
    server = Server(429, 503, call_body())
    chat, sleeps = make(server)
    assert chat(MSGS).tool_calls[0].arguments == ARGS
    assert len(server.requests) == 3 and sleeps == [1.0, 2.0]


def test_openai_honours_numeric_retry_after_capped() -> None:
    server = Server(
        httpx.Response(429, headers={"Retry-After": "7"}),
        httpx.Response(503, headers={"Retry-After": "999"}),
        call_body(),
    )
    chat, sleeps = make(server, max_backoff=30.0)
    chat(MSGS)
    assert sleeps == [7.0, 30.0]


def test_openai_retries_timeouts_then_raises_useful_error() -> None:
    server = Server(httpx.ReadTimeout("read timed out"))
    chat, sleeps = make(server)
    with pytest.raises(ClientError, match=r"network \(ReadTimeout\) after 3 attempts: read timed out"):
        chat(MSGS)
    assert len(server.requests) == 3 and sleeps == [1.0, 2.0]


def test_openai_gives_up_on_persistent_5xx_with_the_body() -> None:
    chat, _ = make(server := Server(502), attempts=4)
    with pytest.raises(ClientError, match=r"HTTP 502 after 4 attempts: error 502 body"):
        chat(MSGS)
    assert len(server.requests) == 4


@pytest.mark.parametrize("status", [400, 404, 422])
def test_openai_does_not_retry_client_errors(status: int) -> None:
    server = Server(status, call_body())
    chat, sleeps = make(server)
    with pytest.raises(ClientError, match=rf"^HTTP {status}: error {status} body$"):
        chat(MSGS)
    assert len(server.requests) == 1 and sleeps == []


def test_openai_401_names_the_missing_key_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TT_MISSING_KEY", raising=False)
    server = Server(401)
    chat, sleeps = make(server, api_key_env="TT_MISSING_KEY")
    with pytest.raises(ClientError, match=r"HTTP 401 \(\$TT_MISSING_KEY is not set\)"):
        chat(MSGS)
    assert "authorization" not in server.requests[0].headers and sleeps == []


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="<html>proxy login</html>"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"error": "x"}),
        httpx.Response(200, json={"choices": ["not a message"]}),
    ],
)
def test_openai_malformed_200_is_a_client_error(response: httpx.Response) -> None:
    chat, _ = make(Server(response))
    with pytest.raises(ClientError, match="bad response"):
        chat(MSGS)


def test_openai_refusal_and_content_filter_are_client_errors() -> None:
    chat, _ = make(Server(ok_body(refusal="I can't help with that")))
    with pytest.raises(ClientError, match="refusal: I can't"):
        chat(MSGS)
    body = ok_body(content="")
    body["choices"][0]["finish_reason"] = "content_filter"
    chat, _ = make(Server(body))
    with pytest.raises(ClientError, match="refusal: content_filter"):
        chat(MSGS)


def test_openai_null_usage_and_think_in_content() -> None:
    body = ok_body(content="<think>user wants refund</think>\n\nAapko ₹3,375 milenge.")
    body["usage"] = {"prompt_tokens": None}
    chat, _ = make(Server(body))
    turn = chat(MSGS)
    assert turn.content == "Aapko ₹3,375 milenge." and turn.usage == {"input_tokens": 0, "output_tokens": 0}


# --- Anthropic client -----------------------------------------------------------------------------------------------


class Block(SimpleNamespace):
    def model_dump(self) -> dict[str, Any]:
        return dict(vars(self))


class FakeMessages:
    def __init__(self, *results: Any) -> None:
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def fake_sdk(*results: Any) -> Any:
    return SimpleNamespace(messages=FakeMessages(*results))


def response(*blocks: Block, stop_reason: str = "tool_use") -> Any:
    usage = SimpleNamespace(input_tokens=120, output_tokens=30)
    return SimpleNamespace(stop_reason=stop_reason, content=list(blocks), usage=usage)


def status_error(cls: type[anthropic.APIStatusError], code: int) -> anthropic.APIStatusError:
    resp = httpx2.Response(code, request=httpx2.Request("POST", "https://example.invalid/v1/messages"))
    return cls(f"status {code}", response=resp, body=None)


def test_anthropic_tool_use_usage_and_request_shape() -> None:
    sdk = fake_sdk(
        response(
            Block(type="thinking", thinking="…", signature="s"),
            Block(type="text", text="Dekhta hoon."),
            Block(type="tool_use", id="t1", name="calculate_refund", input=ARGS),
        )
    )
    chat = anthropic_chat("claude-x", "low", client=sdk)
    turn = chat([{"role": "system", "content": "sys"}, *MSGS])
    assert turn.content == "Dekhta hoon." and [(c.name, c.arguments) for c in turn.tool_calls] == [
        ("calculate_refund", ARGS)
    ]
    assert turn.usage == {"input_tokens": 120, "output_tokens": 30}
    (kw,) = sdk.messages.calls
    assert kw["system"] == "sys" and kw["messages"] == MSGS and kw["output_config"] == {"effort": "low"}
    assert "temperature" not in kw and kw["tool_choice"] == {"type": "auto"}
    assert {t["name"] for t in kw["tools"]} == {"calculate_refund", "explain_rule", "check_tdr_eligibility"}


def test_anthropic_refusal_is_a_client_error() -> None:
    chat = anthropic_chat("claude-x", client=fake_sdk(response(Block(type="text", text=""), stop_reason="refusal")))
    with pytest.raises(ClientError, match="^refusal$"):
        chat(MSGS)


@pytest.mark.parametrize(
    ("exc", "pattern"),
    [
        (status_error(anthropic.RateLimitError, 429), r"HTTP 429 \(RateLimitError\): status 429"),
        (status_error(anthropic.AuthenticationError, 401), r"HTTP 401 \(AuthenticationError\)"),
        (status_error(anthropic.BadRequestError, 400), r"HTTP 400 \(BadRequestError\)"),
        (anthropic.APITimeoutError(httpx2.Request("POST", "https://example.invalid")), r"network \(APITimeoutError\)"),
        (anthropic.AnthropicError("no credentials"), r"AnthropicError: no credentials"),
    ],
)
def test_anthropic_errors_become_client_errors(exc: Exception, pattern: str) -> None:
    chat = anthropic_chat("claude-x", client=fake_sdk(exc))
    with pytest.raises(ClientError, match=pattern):
        chat(MSGS)


def real_sdk(handler: Any, max_retries: int = 2) -> anthropic.Anthropic:
    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    return anthropic.Anthropic(api_key="test", http_client=http, max_retries=max_retries)


def anthropic_reply() -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-x",
        "content": [{"type": "tool_use", "id": "t1", "name": "calculate_refund", "input": ARGS}],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 2},
    }


def test_anthropic_sdk_retries_overloaded_but_not_bad_request() -> None:
    seen: list[int] = []

    def flaky(request: httpx2.Request) -> httpx2.Response:
        seen.append(1)
        if len(seen) == 1:  # retry-after-ms keeps the SDK's backoff to a millisecond
            return httpx2.Response(529, headers={"retry-after-ms": "1"}, json={"type": "error", "error": {}})
        return httpx2.Response(200, json=anthropic_reply())

    turn = anthropic_chat("claude-x", client=real_sdk(flaky))(MSGS)
    assert (
        len(seen) == 2
        and turn.tool_calls[0].arguments == ARGS
        and turn.usage == {"input_tokens": 5, "output_tokens": 2}
    )

    bad: list[int] = []

    def rejects(request: httpx2.Request) -> httpx2.Response:
        bad.append(1)
        error = {"type": "invalid_request_error", "message": "tools.0: bad schema"}
        return httpx2.Response(400, headers={"retry-after-ms": "1"}, json={"type": "error", "error": error})

    with pytest.raises(ClientError, match=r"HTTP 400 .*bad schema"):
        anthropic_chat("claude-x", client=real_sdk(rejects))(MSGS)
    assert len(bad) == 1


def test_chat_from_spec_passes_a_serving_budget_and_keeps_eval_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(clients, "openai_chat", lambda *a, **kw: seen.append(("openai", a, kw)))
    monkeypatch.setattr(clients, "anthropic_chat", lambda *a, **kw: seen.append(("anthropic", a, kw)))
    chat_from_spec("openai:m@http://127.0.0.1:9/v1#KEY")
    chat_from_spec("anthropic:claude-x:low")
    chat_from_spec("openai:m@http://127.0.0.1:9/v1", timeout=20.0, attempts=2, max_backoff=2.0)
    chat_from_spec("anthropic:claude-x", timeout=20.0, attempts=2)
    assert seen == [
        ("openai", ("m", "http://127.0.0.1:9/v1", "KEY"), {}),
        ("anthropic", ("claude-x", "low"), {"timeout": None}),
        ("openai", ("m", "http://127.0.0.1:9/v1", None), {"timeout": 20.0, "attempts": 2, "max_backoff": 2.0}),
        ("anthropic", ("claude-x", None), {"timeout": 20.0, "max_retries": 1}),
    ]
    with pytest.raises(ValueError, match="attempts"):
        chat_from_spec("openai:m", attempts=0)


def test_anthropic_timeout_and_retries_reach_the_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[dict[str, Any]] = []
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: made.append(kw))
    anthropic_chat("claude-x")
    anthropic_chat("claude-x", max_retries=1, timeout=20.0)
    assert made == [{"max_retries": 4}, {"max_retries": 1, "timeout": 20.0}]


def test_openai_serving_budget_bounds_retries_and_backoff() -> None:
    server = Server(httpx.Response(429, headers={"retry-after": "30"}), 503)
    chat, sleeps = make(server, attempts=2, max_backoff=2.0, timeout=20.0)
    with pytest.raises(ClientError, match="after 2 attempts"):
        chat(MSGS)
    assert len(server.requests) == 2 and sleeps == [2.0]


def test_to_anthropic_joins_system_messages() -> None:
    system, messages = to_anthropic([{"role": "system", "content": "a"}, {"role": "system", "content": "b"}, *MSGS])
    assert system == "a\n\nb" and messages == MSGS


# --- turn parsing ---------------------------------------------------------------------------------------------------


def test_from_text_multiple_calls_nested_braces_and_malformed() -> None:
    nested = {"topic": "tdr", "note": {"text": "a } inside {braces}"}}
    text = (
        "Theek hai.\n"
        f"<tool_call>\n{json.dumps({'name': 'calculate_refund', 'arguments': ARGS})}\n</tool_call>\n"
        f"<tool_call>{json.dumps({'name': 'explain_rule', 'arguments': nested})}</tool_call>\n"
        "<tool_call>{'name': 'explain_rule', 'arguments': {}}</tool_call>\n"
        "<tool_call>[1, 2]</tool_call>"
    )
    turn = from_text(text)
    assert [c.name for c in turn.tool_calls] == ["calculate_refund", "explain_rule", "", ""]
    assert turn.tool_calls[0].arguments == ARGS and turn.tool_calls[1].arguments == nested
    assert turn.tool_calls[2].arguments is None and turn.tool_calls[2].raw_arguments.startswith("{'name'")
    assert turn.tool_calls[3].arguments is None
    assert turn.content == "Theek hai."


def test_from_text_arguments_as_string_or_parameters_and_bad_arguments() -> None:
    as_string = from_text(
        f"<tool_call>{json.dumps({'name': 'calculate_refund', 'arguments': json.dumps(ARGS)})}</tool_call>"
    )
    assert as_string.tool_calls[0].arguments == ARGS
    params = from_text(f"<tool_call>{json.dumps({'name': 'calculate_refund', 'parameters': ARGS})}</tool_call>")
    assert params.tool_calls[0].arguments == ARGS
    bad = from_text('<tool_call>{"name": "calculate_refund", "arguments": "{fare: 4500"}</tool_call>')
    assert bad.tool_calls[0].name == "calculate_refund" and bad.tool_calls[0].arguments is None
    nameless = from_text('<tool_call>{"name": null, "arguments": {}}</tool_call>')
    assert nameless.tool_calls[0].name == ""


def test_from_text_unclosed_trailing_call_counts_like_vllm_hermes() -> None:
    turn = from_text(f"ok <tool_call>\n{json.dumps({'name': 'calculate_refund', 'arguments': ARGS})}\n")
    assert turn.tool_calls[0].arguments == ARGS and turn.content == "ok"
    cut = from_text('<tool_call>{"name": "calculate_refund", "argum')
    assert cut.tool_calls[0].arguments is None and cut.content == ""


def test_think_stripping() -> None:
    call = f"<tool_call>{json.dumps({'name': 'calculate_refund', 'arguments': ARGS})}</tool_call>"
    hidden = from_text(f"<think>maybe {call}</think>Aapko ₹3,375 milenge.")
    assert hidden.tool_calls == [] and hidden.content == "Aapko ₹3,375 milenge."
    assert from_text(f"<think>\n\n</think>\n\n{call}").tool_calls[0].arguments == ARGS
    # template opened <think> in the prompt: only the close appears in the completion
    assert strip_think("reasoning {call} here</think>\nJawab") == "\nJawab"
    # cut off mid-thought: nothing after <think> is a reply
    assert from_text(f"<think>let me call {call}").tool_calls == []
    assert strip_think("<think>a</think>x<think>b</think>y") == "xy"


def test_from_openai_message_odd_shapes() -> None:
    parts = from_openai_message({"content": [{"type": "text", "text": "Na"}, {"type": "text", "text": "maste"}]})
    assert parts.content == "Namaste"
    nulls = from_openai_message({"content": None, "tool_calls": [{"function": {"name": None, "arguments": None}}]})
    assert nulls.tool_calls[0].name == "" and nulls.tool_calls[0].arguments is None
    as_dict = from_openai_message({"tool_calls": [{"function": {"name": "calculate_refund", "arguments": ARGS}}]})
    assert as_dict.tool_calls[0].arguments == ARGS
    assert from_openai_message({"content": "plain"}).content == "plain"


def test_from_anthropic_content_tool_use_and_refusal_shapes() -> None:
    blocks = [
        {"type": "redacted_thinking", "data": "xx"},
        {"type": "text", "text": "दो "},
        {"type": "tool_use", "id": "a", "name": "calculate_refund", "input": {"travel_class": "थ्री एसी"}},
        {"type": "text", "text": "calls"},
        {"type": "tool_use", "id": "b", "name": "explain_rule", "input": {}},
        {"type": "tool_use", "id": "c", "name": "explain_rule", "input": "not a dict"},
    ]
    turn = from_anthropic_content(blocks)
    assert turn.content == "दो calls"
    assert [c.name for c in turn.tool_calls] == ["calculate_refund", "explain_rule", "explain_rule"]
    assert turn.tool_calls[0].raw_arguments == '{"travel_class": "थ्री एसी"}'
    assert turn.tool_calls[1].arguments == {} and turn.tool_calls[2].arguments is None
    # a refusal arrives as text (or nothing) with no tool call; anthropic_chat masks it by stop_reason
    assert from_anthropic_content([]).tool_calls == [] and from_anthropic_content([]).content == ""


# --- eval harness ---------------------------------------------------------------------------------------------------


def test_truncated_last_line_resumes_without_double_counting(tmp_path: Path) -> None:
    examples = TEST[:6]
    run = tmp_path / "run.jsonl"
    first = {"id": examples[0].id, "turn": oracle(examples[0]).model_dump(), "seconds": 0.1}
    partial = json.dumps({"id": examples[1].id, "turn": oracle(examples[1]).model_dump()})[:40]
    run.write_text(json.dumps(first) + "\n" + partial, encoding="utf-8")
    asked: list[str] = []

    def client(ex):
        asked.append(ex.id)
        return oracle(ex)

    rows = run_model(client, examples, run, workers=2)
    assert sorted(asked) == sorted(e.id for e in examples[1:])
    lines = run.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["id"] for line in lines].count(examples[0].id) == 1 and len(lines) == 6
    report = score(examples, rows)
    assert report["masked"] == 0 and report["groups"]["all"]["n"] == 6 and report["groups"]["all"]["strict"] == 1.0
    # a third run asks nothing
    run_model(client, examples, run)
    assert len(asked) == 5


def test_load_run_keeps_an_answer_over_a_later_failure(tmp_path: Path) -> None:
    ex = TEST[0]
    good = {"id": ex.id, "turn": oracle(ex).model_dump()}
    bad = {"id": ex.id, "turn": None, "error": "HTTP 503"}
    run = tmp_path / "run.jsonl"
    run.write_text("\n".join(json.dumps(r) for r in [bad, good, bad, good]) + "\n{not json\n", encoding="utf-8")
    rows = _load_run(run)
    assert list(rows) == [ex.id] and rows[ex.id]["turn"] is not None
    assert score([ex], rows)["groups"]["all"]["n"] == 1


def test_masked_failures_leave_the_denominator_and_are_reported(tmp_path: Path) -> None:
    examples = TEST[:10]
    failing = {examples[2].id, examples[5].id, examples[7].id}

    def client(ex):
        if ex.id == examples[7].id:
            raise ClientError("refusal")
        if ex.id in failing:
            raise ClientError("HTTP 503 after 3 attempts: upstream down")
        turn = oracle(ex)
        turn.usage = {"input_tokens": 10, "output_tokens": 3}
        return turn

    run = tmp_path / "run.jsonl"
    report = score(examples, run_model(client, examples, run, workers=3))
    assert report["masked"] == 3 and report["groups"]["all"]["n"] == 7 and report["groups"]["all"]["strict"] == 1.0
    assert report["masked_reasons"] == {"HTTP 503 after 3 attempts": 2, "refusal": 1}
    assert report["usage"] == {"input_tokens": 70, "output_tokens": 21}
    md = render_markdown("m", "test", report)
    assert "3 masked" in md and "HTTP 503 after 3 attempts ×2" in md
    # a resumed run asks only for the masked ones and, once they answer, nothing is masked
    asked: list[str] = []
    again = score(examples, run_model(lambda ex: asked.append(ex.id) or oracle(ex), examples, run))
    assert sorted(asked) == sorted(failing) and again["masked"] == 0 and again["masked_reasons"] == {}
    assert again["groups"]["all"]["n"] == 10


def test_all_masked_renders_without_a_table() -> None:
    report = score(TEST[:3], {})
    assert report["masked"] == 3 and report["groups"] == {} and report["masked_reasons"] == {"not run": 3}
    assert "Nothing was scored." in render_markdown("m", "test", report)


def test_wilson_edge_cases() -> None:
    assert wilson(0, 0) == (0.0, 0.0)
    assert wilson(1, 1) == (0.2065, 1.0)
    assert wilson(0, 1) == (0.0, 0.7935)
    lo, hi = wilson(10, 10)
    assert hi == 1.0 and 0.72 < lo < 0.73
    assert wilson(0, 10)[0] == 0.0
    for k in range(0, 21):  # symmetric: k of n passing mirrors n-k failing
        lo, hi = wilson(k, 20)
        mlo, mhi = wilson(20 - k, 20)
        assert 0.0 <= lo <= k / 20 <= hi <= 1.0
        assert abs(lo - (1 - mhi)) < 2e-4 and abs(hi - (1 - mlo)) < 2e-4
    for bad in [(3, 2), (-1, 5)]:
        with pytest.raises(ValueError):
            wilson(*bad)
