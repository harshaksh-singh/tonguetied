"""End-to-end checks of the served agent through its HTTP contract only (README, app.py docstring).

The same user flow as scripts/smoke.py runs in process and over a real uvicorn; the rest covers concurrency, the
kill switch, deletion and redaction by reading the SQLite file directly.
"""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tonguetied.rules_agent import respond
from tonguetied.serve.agent import Model, Router
from tonguetied.serve.app import create_app
from tonguetied.turns import Turn

ROOT = Path(__file__).resolve().parents[1]
WAIT = 30.0  # seconds: an upper bound on a hang, never a timing assumption
PNR = "4523891234"
PNR_DEVA = PNR.translate(str.maketrans("0123456789", "०१२३४५६७८९"))


def _load_smoke() -> Any:
    spec = importlib.util.spec_from_file_location("tt_smoke", ROOT / "scripts" / "smoke.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve the module by name
    spec.loader.exec_module(module)
    return module


smoke = _load_smoke()


def client(tmp_path: Path, chat: Callable[[list[dict[str, Any]]], Turn] = respond, **kw: Any) -> TestClient:
    settings: dict[str, Any] = dict(invite_codes=set(), daily_spend_usd=2.0, session_daily_messages=15)
    settings |= kw
    settings.setdefault("admin_token", "adm")
    return TestClient(create_app(router=Router(Model("rules", chat)), db=str(tmp_path / "e2e.db"), **settings))


def in_process(c: TestClient) -> Callable[[str, str, dict[str, Any] | None, str | None], tuple[int, Any]]:
    def call(method: str, path: str, body: dict[str, Any] | None, token: str | None) -> tuple[int, Any]:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        r = c.request(method, path, json=body, headers=headers)
        if not r.content:
            return r.status_code, None
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, r.text

    return call


def session(c: TestClient, **body: Any) -> tuple[str, dict[str, str]]:
    r = c.post("/v1/sessions", json={"age_confirmed": True, "consent": True, **body})
    assert r.status_code == 201, r.text
    s = r.json()
    return s["session_id"], {"Authorization": f"Bearer {s['token']}"}


def db_cells(path: Path) -> list[str]:
    """Every value in every table of the SQLite file, as text, read through a separate connection."""
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return [str(v) for t in tables for row in db.execute(f'SELECT * FROM "{t}"') for v in row if v is not None]


def db_bytes(path: Path) -> bytes:
    """The database file and its WAL as written to disk, including freed pages."""
    return b"".join(p.read_bytes() for p in (path, Path(f"{path}-wal")) if p.exists())


def failed(checks: list[Any]) -> list[str]:
    return [f"{c.name}: {c.detail}" for c in checks if not c.ok]


def test_the_smoke_flow_in_process(tmp_path: Path) -> None:
    c = client(tmp_path, invite_codes={"inv-1"}, admin_token="adm-e2e")
    checks = smoke.run_flow(in_process(c), invite_code="inv-1", admin_token="adm-e2e")
    assert len(checks) > 40 and not failed(checks), smoke.table(checks)


def test_the_smoke_script_over_real_http() -> None:
    checks = smoke.run()
    assert len(checks) > 40 and not failed(checks), smoke.table(checks)


def test_concurrent_sends_on_one_session_never_exceed_the_quota(tmp_path: Path) -> None:
    """20 requests released together by a barrier; every one that reaches the model is held there until all 20 are
    either inside the model or answered, so a check-then-record quota lets all 20 through every time."""
    quota, senders = 3, 20
    lock = threading.Condition()
    in_model: set[int] = set()
    statuses: list[int] = []
    release = threading.Event()
    stuck: list[str] = []

    def held(messages: list[dict[str, Any]]) -> Turn:
        with lock:
            in_model.add(threading.get_ident())
            lock.notify_all()
        if not release.wait(WAIT):
            stuck.append("model was never released")
        return respond(messages)

    c = client(tmp_path, held, session_daily_messages=quota)
    sid, headers = session(c)
    url = f"/v1/sessions/{sid}/messages"
    start = threading.Barrier(senders)

    def send() -> None:
        try:
            start.wait(WAIT)
            code = c.post(url, json={"text": smoke.HINGLISH}, headers=headers).status_code
        except Exception as exc:  # recorded, so the main thread's wait still ends
            stuck.append(f"{type(exc).__name__}: {exc}")
            code = -1
        with lock:
            statuses.append(code)
            lock.notify_all()

    threads = [threading.Thread(target=send, daemon=True) for _ in range(senders)]
    for t in threads:
        t.start()
    with lock:
        settled = lock.wait_for(lambda: len(in_model) + len(statuses) >= senders, WAIT)
    release.set()
    for t in threads:
        t.join(WAIT)

    assert settled and not stuck and len(statuses) == senders, (settled, stuck, statuses)
    accepted = statuses.count(200)
    assert accepted <= quota, f"over-accepted: {accepted} of {senders} concurrent sends passed a quota of {quota}"
    assert sorted(statuses) == [200] * quota + [429] * (senders - quota), statuses
    assert c.post(url, json={"text": smoke.HINGLISH}, headers=headers).status_code == 429
    m = c.get("/v1/metrics", headers={"Authorization": "Bearer adm"}).json()
    assert m["replies"] == quota


def test_concurrent_turns_on_different_sessions_never_exceed_the_spend_cap(tmp_path: Path) -> None:
    """As above, across 20 sessions: each turn costs exactly its estimate, so a check made before any of them has
    spent (and recorded only after) would let every one through."""
    cap, estimate, senders = 1.0, 0.25, 20
    lock = threading.Condition()
    in_model: set[int] = set()
    statuses: list[int] = []
    release = threading.Event()
    stuck: list[str] = []

    def held(messages: list[dict[str, Any]]) -> Turn:
        with lock:
            in_model.add(threading.get_ident())
            lock.notify_all()
        if not release.wait(WAIT):
            stuck.append("model was never released")
        t = respond(messages)
        t.usage = {"input_tokens": 125_000, "output_tokens": 0}  # $0.125 a call, two calls a turn: the estimate
        return t

    app = create_app(
        router=Router(Model("priced", held, (1.0, 0.0))),
        db=str(tmp_path / "e2e.db"),
        invite_codes=set(),
        daily_spend_usd=cap,
        session_daily_messages=15,
        admin_token="adm",
        turn_estimate_usd=estimate,
    )
    c = TestClient(app)
    sessions = [session(c) for _ in range(senders)]
    start = threading.Barrier(senders)

    def send(sid: str, headers: dict[str, str]) -> None:
        try:
            start.wait(WAIT)
            code = c.post(f"/v1/sessions/{sid}/messages", json={"text": smoke.HINGLISH}, headers=headers).status_code
        except Exception as exc:  # recorded, so the main thread's wait still ends
            stuck.append(f"{type(exc).__name__}: {exc}")
            code = -1
        with lock:
            statuses.append(code)
            lock.notify_all()

    threads = [threading.Thread(target=send, args=s, daemon=True) for s in sessions]
    for t in threads:
        t.start()
    with lock:
        settled = lock.wait_for(lambda: len(in_model) + len(statuses) >= senders, WAIT)
    release.set()
    for t in threads:
        t.join(WAIT)

    assert settled and not stuck and len(statuses) == senders, (settled, stuck, statuses)
    allowed = int(cap / estimate)
    assert sorted(statuses) == [200] * allowed + [503] * (senders - allowed), statuses
    m = c.get("/v1/metrics", headers={"Authorization": "Bearer adm"}).json()
    assert m["replies"] == allowed and m["spend_usd"]["today"] <= cap
    assert m["spend_usd"]["total"] == m["spend_usd"]["today"] == cap


def test_kill_switch_answers_503_before_any_model_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def counted(messages: list[dict[str, Any]]) -> Turn:
        calls.append(1)
        return respond(messages)

    c = client(tmp_path, counted)
    sid, headers = session(c)
    url = f"/v1/sessions/{sid}/messages"
    monkeypatch.setenv("TT_KILL_SWITCH", "1")
    assert c.get("/health").json()["kill_switch"] is True
    for text in (smoke.HINGLISH, smoke.DEVANAGARI, smoke.NO_CLASS):
        r = c.post(url, json={"text": text}, headers=headers)
        assert r.status_code == 503 and "error" in r.json(), r.text
    assert calls == []
    assert c.get("/v1/metrics", headers={"Authorization": "Bearer adm"}).json()["replies"] == 0
    monkeypatch.delenv("TT_KILL_SWITCH")
    assert c.get("/health").json()["kill_switch"] is False
    assert c.post(url, json={"text": smoke.HINGLISH}, headers=headers).status_code == 200
    assert calls


def test_deleting_a_session_removes_its_rows_from_the_sqlite_file(tmp_path: Path) -> None:
    c = client(tmp_path)
    gone, gone_auth = session(c, eval_opt_in=True)
    kept, kept_auth = session(c)
    for sid, headers, marker in ((gone, gone_auth, "Wombatpur"), (kept, kept_auth, "Quokkanagar")):
        for text in (smoke.HINGLISH, f"{smoke.NO_CLASS} Station {marker} se"):
            assert c.post(f"/v1/sessions/{sid}/messages", json={"text": text}, headers=headers).status_code == 200
    path = tmp_path / "e2e.db"
    before = db_cells(path)
    assert any(gone in v for v in before) and any("Wombatpur" in v for v in before)

    assert c.delete(f"/v1/sessions/{gone}", headers=gone_auth).status_code == 204
    after = db_cells(path)
    assert not [v for v in after if gone in v], "a row still names the deleted session"
    assert not [v for v in after if "Wombatpur" in v], "the deleted session's text is still stored"
    assert any(kept in v for v in after) and any("Quokkanagar" in v for v in after), "the other session was touched"
    raw = db_bytes(path)
    assert gone.encode() not in raw and b"Wombatpur" not in raw, "deleted data is still readable in the file"
    assert c.post(f"/v1/sessions/{kept}/messages", json={"text": smoke.HINGLISH}, headers=kept_auth).status_code == 200


def test_a_pnr_in_a_message_never_reaches_the_database(tmp_path: Path) -> None:
    c = client(tmp_path)
    sid, headers = session(c, eval_opt_in=True)
    texts = (
        f"PNR {PNR} hai. {smoke.HINGLISH}",
        f"मेरा PNR {PNR_DEVA} है। {smoke.DEVANAGARI}",
        f"pnr:{PNR}, 3AC confirm, ₹4,500, 2 log, 30 ghante baad",
    )
    for text in texts:
        r = c.post(f"/v1/sessions/{sid}/messages", json={"text": text}, headers=headers)
        assert r.status_code == 200, r.text
        assert PNR not in r.text and PNR_DEVA not in r.text
        calls = r.json()["tool_calls"]
        assert calls and calls[0]["arguments"]["total_fare"] == 4500, calls  # the PNR is not read as a fare
    cells = db_cells(tmp_path / "e2e.db")
    stored = [v for v in cells if "3AC" in v]
    assert len(stored) == len(texts) and all("[pnr]" in v for v in stored), stored
    assert not [v for v in cells if PNR in v or PNR_DEVA in v]
    raw = db_bytes(tmp_path / "e2e.db")
    assert PNR.encode() not in raw and PNR_DEVA.encode() not in raw
