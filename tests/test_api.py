"""HTTP-level hardening of the agent service, with the rules agent (no model)."""

import base64
import hashlib
import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import anyio
import pytest
from fastapi.testclient import TestClient

from tonguetied.rules_agent import respond
from tonguetied.serve import app as app_module
from tonguetied.serve.agent import MAX_STEPS, SORRY, Model, Router
from tonguetied.serve.app import MAX_BODY_BYTES, MAX_MESSAGE_CHARS, create_app, page_csp, turn_estimate
from tonguetied.serve.store import Store
from tonguetied.turns import Turn

ASK = "Mera 3AC ka ticket confirm hai, 2 log hain, ₹4,500 ka liya tha, train 30 ghante baad hai, kitna milega?"
PNR = "4523891234"
SECURITY = {
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "x-frame-options": "DENY",
}


class Counting:
    """The rules agent, counting the user turns the 'model' was asked to answer (a tool round trip is one)."""

    def __init__(self, chat: Callable[[list[dict[str, Any]]], Any] = respond) -> None:
        self.calls, self.chat = 0, chat

    def __call__(self, messages: list[dict[str, Any]]) -> Any:
        self.calls += messages[-1]["role"] == "user"
        return self.chat(messages)


def client(tmp_path: Path, chat: Callable[..., Any] = respond, **kw: Any) -> TestClient:
    defaults: dict[str, Any] = dict(
        invite_codes=set(), daily_spend_usd=1.0, session_daily_messages=5, admin_token="adm"
    )
    app = create_app(router=Router(Model("rules", chat)), db=str(tmp_path / "t.db"), **{**defaults, **kw})
    return TestClient(app, raise_server_exceptions=False)


def start(c: TestClient, **body: Any) -> dict[str, Any]:
    r = c.post("/v1/sessions", json={"age_confirmed": True, "consent": True, **body})
    assert r.status_code == 201, r.text
    return r.json()


def auth(s: dict[str, Any]) -> dict[str, str]:
    return {"Authorization": f"Bearer {s['token']}"}


def send(c: TestClient, s: dict[str, Any], text: Any = ASK, headers: dict[str, str] | None = None) -> Any:
    return c.post(f"/v1/sessions/{s['session_id']}/messages", json={"text": text}, headers=headers or auth(s))


def assert_secured(r: Any) -> None:
    for name, value in SECURITY.items():
        assert r.headers.get(name) == value, (r.request.url, name)
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]


def assert_json_error(r: Any, code: int) -> dict[str, Any]:
    assert r.status_code == code, r.text
    assert r.headers["content-type"].startswith("application/json")
    body = r.json()
    assert isinstance(body["error"], str) and body["error"]
    assert "detail" not in body and "Traceback" not in r.text
    return body


def raw(
    app: Any, path: str, method: str = "GET", headers: dict[str, str] | None = None, chunks: tuple[bytes, ...] = ()
) -> tuple[int, dict[str, str], bytes]:
    """Call the ASGI app directly: exact paths and headers that an HTTP client would normalize away."""
    incoming = [{"type": "http.request", "body": b, "more_body": i < len(chunks) - 1} for i, b in enumerate(chunks)]
    incoming = incoming or [{"type": "http.request", "body": b"", "more_body": False}]
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return incoming.pop(0) if incoming else {"type": "http.disconnect"}

    async def out(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()],
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
    }
    anyio.run(app, scope, receive, out)
    head = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return head["status"], {k.decode(): v.decode() for k, v in head["headers"]}, body


# --- security headers -------------------------------------------------------------------------------------------


def test_every_response_carries_the_security_headers(tmp_path: Path) -> None:
    c = client(tmp_path)
    s = start(c)
    responses = [
        c.get("/"),
        c.get("/health"),
        c.get("/v1/notice"),
        c.post("/v1/sessions", json={"age_confirmed": True, "consent": True}),
        send(c, s),
        send(c, s, headers={}),  # 401
        send(c, s, text=""),  # 422
        c.get("/no-such-page"),  # 404
        c.put("/v1/notice"),  # 405
        c.get("/v1/metrics"),  # 401
        c.delete(f"/v1/sessions/{s['session_id']}", headers=auth(s)),  # 204
    ]
    for r in responses:
        assert_secured(r)
    for r in responses:
        api = r.request.url.path.startswith(("/v1/", "/health"))
        assert r.headers["cache-control"] == ("no-store" if api else "no-cache"), r.request.url


def test_the_page_csp_allows_only_its_own_inline_blocks(tmp_path: Path) -> None:
    class Inline(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.blocks: list[str] = []
            self._tag: str | None = None

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            self._tag = tag if tag in ("script", "style") and not dict(attrs).get("src") else None
            if self._tag:
                self.blocks.append("")

        def handle_endtag(self, tag: str) -> None:
            self._tag = None

        def handle_data(self, data: str) -> None:
            if self._tag:
                self.blocks[-1] += data

    r = client(tmp_path).get("/")
    assert r.status_code == 200 and "TongueTied" in r.text
    csp = r.headers["content-security-policy"]
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp
    parser = Inline()
    parser.feed(r.text)
    for block in parser.blocks:
        digest = base64.b64encode(hashlib.sha256(block.encode()).digest()).decode()
        assert f"'sha256-{digest}'" in csp


def test_page_csp_hashes_inline_code_and_skips_external_scripts() -> None:
    html = '<style>b{}</style><script src="/static/app.js"></script><script>go()</script>'
    csp = page_csp(html)
    h = {s: base64.b64encode(hashlib.sha256(s.encode()).digest()).decode() for s in ("b{}", "go()", "")}
    assert f"script-src 'self' 'sha256-{h['go()']}'" in csp
    assert f"style-src 'self' 'sha256-{h['b{}']}'" in csp
    assert h[""] not in csp
    assert "script-src 'self';" in page_csp("<p>no inline code</p>") + ";"


# --- consistent JSON errors -------------------------------------------------------------------------------------


def test_errors_are_json_and_never_echo_the_input(tmp_path: Path) -> None:
    c = client(tmp_path)
    s = start(c)
    assert_json_error(c.get("/no-such-page"), 404)
    r = c.put("/v1/notice")
    assert_json_error(r, 405)
    assert "GET" in r.headers["allow"]
    body = assert_json_error(send(c, s, text=f"PNR {PNR} " + "x" * MAX_MESSAGE_CHARS), 422)
    assert body["fields"][0]["field"] == "text" and PNR not in str(body)
    body = assert_json_error(
        c.post("/v1/sessions", content=b"{not json", headers={"Content-Type": "application/json"}), 422
    )
    assert body["fields"]
    assert_json_error(c.post("/v1/sessions", json=["a list"]), 422)


# --- input validation -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["", "   ", "\n\t ", "x" * (MAX_MESSAGE_CHARS + 1), "nul\x00byte", "bell\x07", 42, None, ["a"]],
)
def test_bad_messages_are_rejected_without_using_the_quota(tmp_path: Path, text: Any) -> None:
    chat = Counting()
    c = client(tmp_path, chat, session_daily_messages=1)
    s = start(c)
    assert_json_error(send(c, s, text=text), 422)
    assert chat.calls == 0
    assert send(c, s).status_code == 200  # the one daily message is still there


def test_messages_at_the_limit_are_accepted_and_trimmed(tmp_path: Path) -> None:
    c = client(tmp_path)
    s = start(c)
    assert send(c, s, text="  " + "a" * MAX_MESSAGE_CHARS + "  ").status_code == 200
    assert send(c, s, text="line one\nline two\ttabbed").status_code == 200
    with sqlite3.connect(tmp_path / "t.db") as db:
        stored = [r[0] for r in db.execute("SELECT content FROM messages WHERE role = 'user' ORDER BY id")]
    assert stored[0] == "a" * MAX_MESSAGE_CHARS


def test_missing_body_and_missing_text_are_422(tmp_path: Path) -> None:
    c = client(tmp_path)
    s = start(c)
    url = f"/v1/sessions/{s['session_id']}/messages"
    assert_json_error(c.post(url, headers=auth(s)), 422)
    assert_json_error(c.post(url, json={}, headers=auth(s)), 422)


def test_oversized_bodies_are_refused_before_parsing(tmp_path: Path) -> None:
    c = client(tmp_path)
    s = start(c)
    big = b'{"text": "' + b"x" * MAX_BODY_BYTES + b'"}'
    r = c.post(
        f"/v1/sessions/{s['session_id']}/messages", content=big, headers={**auth(s), "Content-Type": "application/json"}
    )
    assert_json_error(r, 413)
    assert_secured(r)
    # No Content-Length (chunked): the limit is on the bytes actually received.
    status, headers, body = raw(
        c.app, "/v1/sessions", "POST", {"content-type": "application/json"}, (big[:9000], big[9000:])
    )
    assert status == 413 and b'"error"' in body and headers["x-frame-options"] == "DENY"
    status, _, body = raw(c.app, "/v1/sessions", "POST", {"content-length": "12abc"}, (b"{}",))
    assert status == 400 and b'"error"' in body
    # A body just under the limit still reaches validation.
    near = b'{"text": "' + b"x" * (MAX_BODY_BYTES - 64) + b'"}'
    r = c.post(
        f"/v1/sessions/{s['session_id']}/messages",
        content=near,
        headers={**auth(s), "Content-Type": "application/json"},
    )
    assert r.status_code == 422


@pytest.mark.parametrize(
    "body, code",
    [
        ({"age_confirmed": False, "consent": True}, 400),
        ({"age_confirmed": True, "consent": False}, 400),
        ({"age_confirmed": "true", "consent": True}, 422),
        ({"age_confirmed": 1, "consent": 1}, 422),
        ({"age_confirmed": True, "consent": "yes"}, 422),
        ({"age_confirmed": True}, 422),
        ({"consent": True}, 422),
        ({"age_confirmed": True, "consent": True, "eval_opt_in": "on"}, 422),
        ({"age_confirmed": True, "consent": True, "invite_code": 123}, 422),
        ({"age_confirmed": True, "consent": True, "invite_code": "x" * 65}, 422),
    ],
)
def test_age_and_consent_must_be_real_booleans(tmp_path: Path, body: dict[str, Any], code: int) -> None:
    assert_json_error(client(tmp_path).post("/v1/sessions", json=body), code)


def test_invite_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c = client(tmp_path, invite_codes={"alpha", "beta"})
    for bad in (None, "", "   ", "alph", "alphaa", "ALPHA"):
        assert_json_error(
            c.post("/v1/sessions", json={"age_confirmed": True, "consent": True, "invite_code": bad}), 403
        )
    start(c, invite_code="beta")
    start(c, invite_code="  alpha\n")
    # Open mode ignores whatever code is sent.
    (tmp_path / "open").mkdir()
    start(client(tmp_path / "open", invite_codes=set()), invite_code="anything")
    # From the environment, codes are trimmed and empty entries dropped.
    monkeypatch.setenv("TT_INVITE_CODES", " gamma , ,delta")
    (tmp_path / "env").mkdir()
    c = TestClient(create_app(router=Router(Model("rules", respond)), db=str(tmp_path / "env" / "t.db")))
    start(c, invite_code="gamma")
    assert_json_error(c.post("/v1/sessions", json={"age_confirmed": True, "consent": True, "invite_code": " "}), 403)


def test_invite_and_admin_checks_are_constant_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[bytes, bytes]] = []
    real = app_module.hmac.compare_digest

    def spy(a: bytes, b: bytes) -> bool:
        seen.append((a, b))
        return real(a, b)

    monkeypatch.setattr(app_module.hmac, "compare_digest", spy)
    c = client(tmp_path, invite_codes={"alpha", "beta", "gamma"})
    start(c, invite_code="alpha")
    assert len(seen) == 3  # every code compared, no early exit on the match
    seen.clear()
    assert c.get("/v1/metrics", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert c.get("/v1/metrics", headers={"Authorization": "Bearer adm"}).status_code == 200
    assert seen == [(b"nope", b"adm"), (b"adm", b"adm")]


def test_metrics_day_must_be_a_date(tmp_path: Path) -> None:
    c = client(tmp_path)
    h = {"Authorization": "Bearer adm"}
    assert c.get("/v1/metrics", params={"day": "2026-11-29"}, headers=h).status_code == 200
    assert_json_error(c.get("/v1/metrics", params={"day": "yesterday'; --"}, headers=h), 422)


# --- authentication and status codes ----------------------------------------------------------------------------


def test_401_for_bad_tokens_and_the_same_401_for_other_sessions(tmp_path: Path) -> None:
    c = client(tmp_path)
    mine, theirs = start(c), start(c)
    url = f"/v1/sessions/{mine['session_id']}/messages"
    for headers in (
        {},
        {"Authorization": ""},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer "},
        {"Authorization": f"Basic {mine['token']}"},
        {"Authorization": mine["token"]},
        {"Authorization": "Bearer wrong"},
        {"Authorization": "Bearer " + "x" * 5000},
    ):
        r = c.post(url, json={"text": ASK}, headers=headers)
        assert_json_error(r, 401)
        assert r.headers["www-authenticate"] == "Bearer"
    other = c.post(f"/v1/sessions/{theirs['session_id']}/messages", json={"text": ASK}, headers=auth(mine))
    missing = c.post("/v1/sessions/no-such-session/messages", json={"text": ASK}, headers=auth(mine))
    assert other.status_code == missing.status_code == 401 and other.json() == missing.json()
    assert c.delete(f"/v1/sessions/{theirs['session_id']}", headers=auth(mine)).status_code == 401
    assert send(c, theirs).status_code == 200  # untouched by the failed delete
    # The scheme is case-insensitive.
    assert send(c, mine, headers={"Authorization": f"bearer {mine['token']}"}).status_code == 200


def test_auth_is_checked_before_the_body(tmp_path: Path) -> None:
    c = client(tmp_path)
    s = start(c)
    assert_json_error(send(c, s, text="x" * (MAX_MESSAGE_CHARS + 1), headers={"Authorization": "Bearer wrong"}), 401)


def test_deleted_sessions_are_gone(tmp_path: Path) -> None:
    c = client(tmp_path)
    s = start(c)
    assert send(c, s, text=f"PNR {PNR} hai, {ASK}").status_code == 200
    assert c.delete(f"/v1/sessions/{s['session_id']}", headers=auth(s)).status_code == 204
    assert_json_error(send(c, s), 401)
    assert_json_error(c.delete(f"/v1/sessions/{s['session_id']}", headers=auth(s)), 401)
    with sqlite3.connect(tmp_path / "t.db") as db:
        assert db.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0


# --- kill switch, spend cap and quota ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on"])
def test_kill_switch_stops_before_the_model_and_keeps_the_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    chat = Counting()
    c = client(tmp_path, chat, session_daily_messages=1)
    s = start(c)
    monkeypatch.setenv("TT_KILL_SWITCH", value)
    assert_json_error(send(c, s), 503)
    assert c.get("/health").json()["kill_switch"] is True
    assert chat.calls == 0
    monkeypatch.setenv("TT_KILL_SWITCH", "0")
    assert c.get("/health").json()["kill_switch"] is False
    assert send(c, s).status_code == 200 and chat.calls == 1


def test_spend_cap_stops_before_the_model(tmp_path: Path) -> None:
    chat = Counting()
    c = client(tmp_path, chat, daily_spend_usd=0.0)
    s = start(c)
    r = send(c, s)
    assert_json_error(r, 503)
    assert int(r.headers["retry-after"]) > 0 and chat.calls == 0

    def pricey(messages: list[dict[str, Any]]) -> Any:
        t = respond(messages)
        t.usage = {"input_tokens": 500_000, "output_tokens": 0}  # $1.00 at $2 / Mtok
        return t

    chat = Counting(pricey)
    app = create_app(
        router=Router(Model("pricey", chat, (2.0, 10.0))),
        db=str(tmp_path / "p.db"),
        invite_codes=set(),
        daily_spend_usd=1.0,
        session_daily_messages=5,
    )
    c = TestClient(app)
    s = start(c)
    assert send(c, s).status_code == 200  # this turn spends at least the cap
    assert_json_error(send(c, s), 503)
    assert chat.calls == 1


@pytest.mark.parametrize("quota", [0, 1, 3])
def test_quota_allows_exactly_n_messages(tmp_path: Path, quota: int) -> None:
    chat = Counting()
    c = client(tmp_path, chat, session_daily_messages=quota)
    s = start(c)
    for _ in range(quota):
        assert send(c, s).status_code == 200
    r = send(c, s)
    assert_json_error(r, 429)
    assert int(r.headers["retry-after"]) > 0
    assert chat.calls == quota
    assert send(c, start(c)).status_code == (200 if quota else 429)  # the quota is per session


def priced(cost_per_call: float) -> Callable[[list[dict[str, Any]]], Turn]:
    """The rules agent, each call reporting usage worth `cost_per_call` at $1 per million input tokens."""

    def chat(messages: list[dict[str, Any]]) -> Turn:
        t = respond(messages)
        t.usage = {"input_tokens": round(cost_per_call * 1_000_000), "output_tokens": 0}
        return t

    return chat


def priced_client(tmp_path: Path, chat: Callable[..., Any], **kw: Any) -> TestClient:
    settings: dict[str, Any] = dict(
        invite_codes=set(), daily_spend_usd=1.0, session_daily_messages=5, admin_token="adm"
    )
    app = create_app(router=Router(Model("m", chat, (1.0, 0.0))), db=str(tmp_path / "t.db"), **{**settings, **kw})
    return TestClient(app, raise_server_exceptions=False)


def spend(c: TestClient) -> float:
    return c.app.state.store.spend_today()  # type: ignore[attr-defined]


def test_each_turn_reserves_its_estimate_and_is_settled_at_its_real_cost(tmp_path: Path) -> None:
    c = priced_client(tmp_path, priced(0.05), turn_estimate_usd=0.3, session_daily_messages=1)
    s = start(c)
    assert send(c, s).status_code == 200
    assert spend(c) == pytest.approx(0.1)  # two calls (tool, answer) at $0.05: the estimate is given back
    assert_json_error(send(c, s), 429)
    assert spend(c) == pytest.approx(0.1)  # a refused message releases its reservation
    # The estimate must fit in what is left: 0.1 spent + 0.3 + 0.3 + 0.3 fits a $1 cap, a fourth does not.
    for _ in range(3):
        assert c.app.state.store.try_reserve_spend(0.3, 1.0) is not None  # type: ignore[attr-defined]
    assert_json_error(send(c, start(c)), 503)


def test_a_failed_turn_is_charged_its_estimate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(*_: Any) -> Any:
        raise RuntimeError("down")

    c = priced_client(tmp_path, respond, turn_estimate_usd=0.2)
    s = start(c)
    monkeypatch.setattr(app_module, "run_turn", explode)
    assert_json_error(send(c, s), 503)
    assert spend(c) == pytest.approx(0.2)  # what it spent is unknown, so the estimate stays counted


def test_the_turn_estimate_covers_every_step_on_both_models() -> None:
    router = Router(Model("a", respond, (1.0, 10.0)), Model("b", respond, (2.0, 0.0)))
    i, o = app_module.ESTIMATE_TOKENS
    assert turn_estimate(router) == pytest.approx(MAX_STEPS * (i * 3.0 + o * 10.0) / 1e6)
    assert turn_estimate(Router(Model("rules", respond))) == 0


def test_serving_clients_get_the_serving_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, dict[str, Any]]] = []

    def fake(spec: str, **kw: Any) -> Any:
        seen.append((spec, kw))
        return respond

    monkeypatch.setattr(app_module, "chat_from_spec", fake)
    monkeypatch.setenv("TT_PRIMARY", "openai:small@http://127.0.0.1:9/v1")
    monkeypatch.setenv("TT_FALLBACK", "anthropic:claude-haiku-5-5")
    monkeypatch.delenv("TT_TURN_ESTIMATE_USD", raising=False)
    c = TestClient(create_app(db=str(tmp_path / "t.db"), invite_codes=set()))
    budget = {"timeout": app_module.SERVE_CALL_TIMEOUT_S, "attempts": 2, "max_backoff": app_module.SERVE_MAX_BACKOFF_S}
    assert seen == [("openai:small@http://127.0.0.1:9/v1", budget), ("anthropic:claude-haiku-5-5", budget)]
    # One call, both retries timing out, is well inside the time a turn may take before it answers.
    worst_call = app_module.SERVE_ATTEMPTS * app_module.SERVE_CALL_TIMEOUT_S + app_module.SERVE_MAX_BACKOFF_S
    assert worst_call < app_module.TURN_LIMIT_S < 60
    assert send(c, start(c)).status_code == 200
    # The estimate comes from the Haiku price, and TT_TURN_ESTIMATE_USD replaces it.
    assert c.app.state.store.spend_today() == 0  # type: ignore[attr-defined]
    monkeypatch.setenv("TT_TURN_ESTIMATE_USD", "5")
    (tmp_path / "e").mkdir()
    c = TestClient(create_app(db=str(tmp_path / "e" / "t.db"), invite_codes=set(), daily_spend_usd=4.0))
    assert_json_error(send(c, start(c)), 503)


def test_no_model_call_starts_after_the_turn_deadline(tmp_path: Path) -> None:
    chat = Counting()
    c = client(tmp_path, chat, turn_deadline_s=0.0)
    s = start(c)
    r = send(c, s)
    assert r.status_code == 200 and r.json()["reply"] == SORRY["hi-Latn"] and chat.calls == 0
    m = c.get("/v1/metrics", headers={"Authorization": "Bearer adm"}).json()
    assert m["flag_rates"]["turn_deadline"] == 1.0


def test_a_turn_past_the_time_limit_answers_503_and_is_settled_when_it_ends(tmp_path: Path) -> None:
    release, entered = threading.Event(), threading.Event()
    inner = priced(0.05)

    def slow(messages: list[dict[str, Any]]) -> Turn:
        entered.set()
        assert release.wait(30)
        return inner(messages)

    c = priced_client(tmp_path, slow, turn_estimate_usd=0.5, turn_limit_s=0.05)
    s = start(c)
    r = send(c, s)
    body = assert_json_error(r, 503)
    assert body["error"] == "the model took too long; try again in a moment"
    assert entered.wait(30)
    assert spend(c) == pytest.approx(0.5)  # still running: counted at the estimate
    release.set()
    end = time.monotonic() + 30
    while spend(c) != pytest.approx(0.1) and time.monotonic() < end:
        time.sleep(0.01)
    assert spend(c) == pytest.approx(0.1)
    m = c.get("/v1/metrics", headers={"Authorization": "Bearer adm"}).json()
    assert m["replies"] == 0  # the reply nobody waited for is not stored


def test_a_session_from_an_older_notice_gets_409(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chat = Counting()
    c = client(tmp_path, chat, session_daily_messages=1)
    old = start(c)
    monkeypatch.setattr(app_module, "NOTICE_VERSION", "2099-01-01")
    r = send(c, old)
    assert_json_error(r, 409)
    assert r.json() == {"error": "notice changed"} and chat.calls == 0
    assert c.app.state.store.user_messages_today(old["session_id"]) == 0  # type: ignore[attr-defined]
    assert c.delete(f"/v1/sessions/{old['session_id']}", headers=auth(old)).status_code == 204
    new = start(c)
    assert new["notice_version"] == "2099-01-01" and send(c, new).status_code == 200


def test_lifespan_closes_the_store_and_startup_applies_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t.db"
    with Store(path) as store:
        store.create_session("old", "tok", "n1", False)
        store.add_message("old", "user", "long ago")
    with sqlite3.connect(path) as db:
        db.execute("UPDATE messages SET created_at = created_at - 40 * 86400")
        db.execute("UPDATE sessions SET created_at = created_at - 40 * 86400")

    def count() -> int:
        with sqlite3.connect(path) as db:
            return db.execute("SELECT COUNT(*) FROM messages").fetchone()[0]

    monkeypatch.setenv("TT_RETENTION_DAYS", "0")
    create_app(router=Router(Model("rules", respond)), db=str(path)).state.store.close()
    assert count() == 1  # 0 keeps everything
    monkeypatch.setenv("TT_RETENTION_DAYS", "60")
    create_app(router=Router(Model("rules", respond)), db=str(path)).state.store.close()
    assert count() == 1
    monkeypatch.delenv("TT_RETENTION_DAYS")
    app = create_app(router=Router(Model("rules", respond)), db=str(path))  # default 30 days
    assert count() == 0
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
    with pytest.raises(sqlite3.ProgrammingError):
        app.state.store.counts()


# --- model failures and logs ------------------------------------------------------------------------------------


def test_a_model_exception_never_reaches_the_client(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    def explode(_: Any) -> Any:
        raise RuntimeError(f"upstream said: {PNR} {ASK}")

    caplog.set_level(logging.DEBUG)
    c = client(tmp_path, explode)
    s = start(c)
    r = send(c, s)
    # The agent may turn it into its "sorry" reply or let it escape to the route; either way nothing leaks.
    assert r.status_code in (200, 503) and "upstream said" not in r.text and "Traceback" not in r.text
    assert PNR not in caplog.text and "upstream said" not in caplog.text


def test_an_exception_escaping_the_agent_is_a_plain_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def explode(*_: Any) -> Any:
        raise RuntimeError(f"upstream said: {PNR} {ASK}")

    caplog.set_level(logging.DEBUG)
    c = client(tmp_path)
    s = start(c)
    monkeypatch.setattr(app_module, "run_turn", explode)
    r = send(c, s)
    body = assert_json_error(r, 503)
    assert body == {"error": "the model is unavailable; try again in a moment"}
    assert_secured(r)
    assert PNR not in caplog.text and "upstream said" not in caplog.text
    assert "RuntimeError" in caplog.text
    m = c.get("/v1/metrics", headers={"Authorization": "Bearer adm"}).json()
    assert m["replies"] == 0


def test_an_unexpected_server_error_is_a_plain_json_500(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(text: str) -> str:
        raise ValueError(f"cannot redact {text}")

    caplog.set_level(logging.DEBUG)
    c = client(tmp_path)
    s = start(c)
    monkeypatch.setattr(app_module, "redact", broken)
    r = send(c, s, text=f"my PNR is {PNR}")
    assert assert_json_error(r, 500) == {"error": "internal error"}
    assert_secured(r)
    assert r.headers["cache-control"] == "no-store"
    assert PNR not in caplog.text and "ValueError" in caplog.text


def test_no_user_text_or_identifier_in_logs_or_storage(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    c = client(tmp_path)
    s = start(c)
    text = f"PNR {PNR}, phone 9876543210, mail a.b@x.in. {ASK}"
    assert send(c, s, text=text).status_code == 200
    assert send(c, s, text="").status_code == 422
    for secret in (PNR, "9876543210", "a.b@x.in", "kitna milega"):
        assert secret not in caplog.text
    with sqlite3.connect(tmp_path / "t.db") as db:
        dump = "\n".join(db.iterdump())
    assert PNR not in dump and "9876543210" not in dump and "[pnr]" in dump


# --- static files -----------------------------------------------------------------------------------------------


def static_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<html><title>TongueTied</title><script>console.log(1)</script></html>")
    (static / "app.js").write_text("export const x = 1;")
    (static / "site.css").write_text("body{}")
    (static / ".env.js").write_text("hidden")
    (static / "notes.txt").write_text("not an asset")
    (static / "page.html").write_text("<p>no</p>")
    (tmp_path / "outside.js").write_text("SECRET")
    (static / "link.js").symlink_to(tmp_path / "outside.js")
    monkeypatch.setattr(app_module, "STATIC", static)
    return client(tmp_path)


def test_static_assets_are_served_with_headers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c = static_client(tmp_path, monkeypatch)
    js = c.get("/static/app.js")
    assert js.status_code == 200 and js.text == "export const x = 1;"
    assert "javascript" in js.headers["content-type"]
    assert_secured(js)
    assert js.headers["cache-control"] == "no-cache"
    css = c.get("/static/site.css")
    assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")
    digest = base64.b64encode(hashlib.sha256(b"console.log(1)").digest()).decode()
    assert f"'sha256-{digest}'" in c.get("/").headers["content-security-policy"]
    assert_json_error(c.post("/static/app.js"), 405)


@pytest.mark.parametrize(
    "path",
    [
        "/static/../outside.js",
        "/static/../../app.py",
        "/static//etc/passwd",
        "/static/sub/../../outside.js",
        "/static/link.js",
        "/static/.env.js",
        "/static/notes.txt",
        "/static/page.html",
        "/static/index.html",
        "/static/",
        "/static/missing.js",
        "/static/a\x00.js",
    ],
)
def test_static_route_refuses_traversal_and_non_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    c = static_client(tmp_path, monkeypatch)
    status, headers, body = raw(c.app, path)
    assert status == 404, (path, status, body)
    assert b"SECRET" not in body and b'"error"' in body
    assert headers["x-content-type-options"] == "nosniff"
