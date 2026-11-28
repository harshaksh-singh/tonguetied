from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tonguetied.clients import ClientError
from tonguetied.rules_agent import respond
from tonguetied.serve.agent import Model, Router, run_turn
from tonguetied.serve.app import create_app
from tonguetied.serve.redact import redact
from tonguetied.turns import ToolCall, Turn

ASK = "Mera 3AC ka ticket confirm hai, 2 log hain, ₹4,500 ka liya tha, train 30 ghante baad hai, kitna milega?"


def app_with(tmp_path: Path, router: Router | None = None, **kw) -> TestClient:
    router = router or Router(Model("rules", respond))
    defaults = dict(invite_codes=set(), daily_spend_usd=1.0, session_daily_messages=5, admin_token="adm")
    return TestClient(create_app(router=router, db=str(tmp_path / "t.db"), **{**defaults, **kw}))


def start(client: TestClient, **body) -> dict:
    r = client.post("/v1/sessions", json={"age_confirmed": True, "consent": True, **body})
    assert r.status_code == 201, r.text
    return r.json()


def auth(s: dict) -> dict:
    return {"Authorization": f"Bearer {s['token']}"}


def test_redact_keeps_amounts_and_removes_identifiers() -> None:
    assert redact("₹1,50,000 ka ticket") == "₹1,50,000 ka ticket"
    assert redact("PNR 4523891234, call 9876543210, mail a.b@x.in") == "PNR [pnr], call [phone], mail [email]"
    assert redact("aadhaar 1234 5678 9012") == "aadhaar [aadhaar]"
    assert redact("४५०० रुपये") == "४५०० रुपये"


def test_consent_is_required_and_invites_are_checked(tmp_path: Path) -> None:
    c = app_with(tmp_path, invite_codes={"abc"})
    assert c.post("/v1/sessions", json={"age_confirmed": False, "consent": True}).status_code == 400
    assert c.post("/v1/sessions", json={"age_confirmed": True, "consent": True}).status_code == 403
    start(c, invite_code="abc")


def test_a_refund_conversation_end_to_end(tmp_path: Path) -> None:
    c = app_with(tmp_path)
    s = start(c)
    r = c.post(f"/v1/sessions/{s['session_id']}/messages", json={"text": ASK}, headers=auth(s))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["tool_calls"][0]["name"] == "calculate_refund"
    refund = body["tool_calls"][0]["result"]["refund"]
    assert f"{refund:,}".replace(",", "") in body["reply"].replace(",", "")
    assert body["lang"] == "hi-Latn" and body["unofficial_estimate"] is True
    m = c.get("/v1/metrics", headers={"Authorization": "Bearer adm"}).json()
    assert m["replies"] == 1 and m["activated_sessions"] == 1 and m["flag_rates"]["language_mismatch"] == 0


def test_tokens_quotas_kill_switch_and_deletion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c = app_with(tmp_path, session_daily_messages=2)
    s = start(c)
    url = f"/v1/sessions/{s['session_id']}/messages"
    assert c.post(url, json={"text": ASK}).status_code == 401
    assert c.post(url, json={"text": ASK}, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert c.post(url, json={"text": "x" * 1001}, headers=auth(s)).status_code == 422
    for _ in range(2):
        assert c.post(url, json={"text": ASK}, headers=auth(s)).status_code == 200
    assert c.post(url, json={"text": ASK}, headers=auth(s)).status_code == 429
    monkeypatch.setenv("TT_KILL_SWITCH", "1")
    s2 = start(c)
    assert c.post(f"/v1/sessions/{s2['session_id']}/messages", json={"text": ASK}, headers=auth(s2)).status_code == 503
    monkeypatch.delenv("TT_KILL_SWITCH")
    assert c.delete(f"/v1/sessions/{s['session_id']}", headers=auth(s)).status_code == 204
    assert c.post(url, json={"text": ASK}, headers=auth(s)).status_code == 401
    assert c.get("/v1/metrics").status_code == 401


def test_spend_cap_stops_model_calls(tmp_path: Path) -> None:
    def pricey(messages):
        t = respond(messages)
        t.usage = {"input_tokens": 1_000_000, "output_tokens": 0}
        return t

    c = app_with(tmp_path, router=Router(Model("pricey", pricey, (2.0, 10.0))), daily_spend_usd=1.0)
    s = start(c)
    url = f"/v1/sessions/{s['session_id']}/messages"
    assert c.post(url, json={"text": ASK}, headers=auth(s)).status_code == 200  # this call spends $4+
    assert c.post(url, json={"text": ASK}, headers=auth(s)).status_code == 503


def test_router_falls_back_on_errors_and_invalid_calls() -> None:
    def broken(_):
        raise ClientError("HTTP 503")

    def invalid(_):
        return Turn(tool_calls=[ToolCall(name="calculate_refund", arguments={"travel_class": "XX"})])

    for primary in (broken, invalid):
        reply = run_turn(Router(Model("small", primary), Model("api", respond)), [], ASK)
        assert reply.fell_back and reply.tool_calls and "api" in reply.model
    reply = run_turn(Router(Model("small", broken)), [], ASK)
    assert reply.flags["model_unavailable"] and "Maaf" in reply.text


def test_online_checks_flag_unbacked_amounts_and_language() -> None:
    def liar(_):
        return Turn(content="You will get ₹9,999 back.")

    reply = run_turn(Router(Model("liar", liar)), [], ASK)
    assert reply.flags["unbacked_amount"] and reply.flags["language_mismatch"]


def test_the_page_and_health(tmp_path: Path) -> None:
    c = app_with(tmp_path)
    assert "TongueTied" in c.get("/").text
    assert c.get("/health").json()["ok"]
    assert c.get("/v1/notice").json()["rules_verified"] is False
