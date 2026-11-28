"""Smoke-test the served agent over real HTTP: start uvicorn on a free local port, run one user's flow, stop it.

    uv run python scripts/smoke.py          # exit 1 if any check fails

The server runs the rules agent (no model, no network) on a temporary database, with an invite code and an admin
token set through the environment as in the README. `run_flow` takes any `call` function, so the tests run the
same flow in process through FastAPI's TestClient.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# (method, path, json body or None, bearer token or None) -> (status, parsed JSON, or text when the body is not JSON)
Call = Callable[[str, str, dict[str, Any] | None, str | None], tuple[int, Any]]

HINGLISH = "Mera 3AC ka ticket confirm hai, 2 log hain, ₹4,500 ka liya tha, train 30 ghante baad hai, kitna milega?"
DEVANAGARI = "मेरा 3AC का टिकट कन्फर्म है, 2 लोग हैं, ₹4,500 का लिया था, ट्रेन 30 घंटे बाद है, कितना मिलेगा?"
NO_CLASS = "Mera ticket confirm hai, 2 log hain, ₹4,500 ka liya tha, train 30 ghante baad hai, kitna refund milega?"
BARE_ANSWER = "3AC"
EXPECTED_REFUND = 3375  # 25% tier (24-72 h) on ₹4,500 for two passengers, from the rules table


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


class _Abort(Exception):
    """A step the rest of the flow depends on failed."""


def run_flow(call: Call, *, invite_code: str, admin_token: str) -> list[Check]:
    """Notice, consent, three conversations, metrics, deletion. Expects a fresh database and the rules agent."""
    checks: list[Check] = []

    def check(name: str, ok: object, detail: Any = "", *, required: bool = False) -> bool:
        checks.append(Check(name, bool(ok), "" if ok else str(detail)[:300]))
        if required and not ok:
            raise _Abort(name)
        return bool(ok)

    def refund_reply(name: str, text: str, lang: str, token: str, session_id: str) -> None:
        status, body = call("POST", f"/v1/sessions/{session_id}/messages", {"text": text}, token)
        if not check(f"{name}: 200", status == 200, f"{status} {body}"):
            return
        calls = body.get("tool_calls") or []
        check(f"{name}: calculate_refund", calls and calls[0]["name"] == "calculate_refund", calls)
        refund = calls[0]["result"].get("refund") if calls else None
        check(f"{name}: refund {EXPECTED_REFUND}", refund == EXPECTED_REFUND, refund)
        check(f"{name}: amount in reply", f"{EXPECTED_REFUND:,}" in body["reply"], body["reply"])
        check(f"{name}: lang {lang}", body["lang"] == lang, body["lang"])
        check(f"{name}: marked unofficial", body["unofficial_estimate"] is (not notice["rules_verified"]), body)

    try:
        status, health = call("GET", "/health", None, None)
        check("health", status == 200 and health["ok"] and not health["kill_switch"], health, required=True)
        status, page = call("GET", "/", None, None)
        check("chat page", status == 200 and "TongueTied" in str(page), status)
        status, notice = call("GET", "/v1/notice", None, None)
        check("notice", status == 200 and notice["version"] and notice["data"], notice, required=True)

        consent = {"age_confirmed": True, "consent": True}
        status, body = call("POST", "/v1/sessions", {**consent, "consent": False, "invite_code": invite_code}, None)
        check("session without consent: 400", status == 400, status)
        status, body = call(
            "POST", "/v1/sessions", {**consent, "age_confirmed": False, "invite_code": invite_code}, None
        )
        check("session under 18: 400", status == 400, status)
        status, body = call("POST", "/v1/sessions", consent, None)
        check("session without invite: 403", status == 403, status)
        status, body = call("POST", "/v1/sessions", {**consent, "invite_code": "not-" + invite_code}, None)
        check("session with wrong invite: 403", status == 403, status)
        status, session = call("POST", "/v1/sessions", {**consent, "invite_code": invite_code}, None)
        check("session created: 201", status == 201 and session.get("token"), f"{status} {session}", required=True)
        check("session notice version", session.get("notice_version") == notice["version"], session)
        sid, token = session["session_id"], session["token"]
        url = f"/v1/sessions/{sid}/messages"

        status, _ = call("POST", url, {"text": HINGLISH}, None)
        check("message without token: 401", status == 401, status)
        status, _ = call("POST", url, {"text": HINGLISH}, "wrong-" + token)
        check("message with wrong token: 401", status == 401, status)
        status, _ = call("POST", url, {"text": ""}, token)
        check("empty message: 422", status == 422, status)

        refund_reply("hinglish", HINGLISH, "hi-Latn", token, sid)
        refund_reply("devanagari", DEVANAGARI, "hi-Deva", token, sid)

        status, body = call("POST", url, {"text": NO_CLASS}, token)
        if check("clarify: 200", status == 200, f"{status} {body}"):
            check("clarify: no tool call", body["tool_calls"] == [], body["tool_calls"])
            check("clarify: asks a question", body["reply"].rstrip().endswith("?"), body["reply"])
            check("clarify: lang hi-Latn", body["lang"] == "hi-Latn", body["lang"])
        status, body = call("POST", url, {"text": BARE_ANSWER}, token)
        if check("bare answer: 200", status == 200, f"{status} {body}"):
            check("bare answer keeps hi-Latn", body["lang"] == "hi-Latn", body["lang"])
        replies = 4

        status, _ = call("GET", "/v1/metrics", None, None)
        check("metrics without token: 401", status == 401, status)
        status, _ = call("GET", "/v1/metrics", None, token)
        check("metrics with session token: 401", status == 401, status)
        status, m = call("GET", "/v1/metrics", None, admin_token)
        if check("metrics: 200", status == 200, f"{status} {m}"):
            check(f"metrics: {replies} replies", m["replies"] == replies, m)
            check("metrics: 1 activated session", m["sessions"] == 1 and m["activated_sessions"] == 1, m)
            check("metrics: latency counted", m["latency_ms"]["n"] == replies and m["latency_ms"]["p95"] is not None, m)
            check("metrics: no fallback", m["fallback_rate"] == 0, m)
            check("metrics: language flag rate", "language_mismatch" in m["flag_rates"], m["flag_rates"])
            check("metrics: no spend", m["spend_usd"]["today"] == 0, m["spend_usd"])

        status, _ = call("DELETE", f"/v1/sessions/{sid}", None, None)
        check("delete without token: 401", status == 401, status)
        status, _ = call("DELETE", f"/v1/sessions/{sid}", None, token)
        check("delete: 204", status == 204, status, required=True)
        status, _ = call("POST", url, {"text": HINGLISH}, token)
        check("token after delete: 401", status == 401, status)
        status, _ = call("DELETE", f"/v1/sessions/{sid}", None, token)
        check("delete again: 401", status == 401, status)
        status, m = call("GET", "/v1/metrics", None, admin_token)
        check("metrics after delete: nothing left", status == 200 and m["sessions"] == 0 and m["replies"] == 0, m)
    except _Abort:
        pass
    except Exception as exc:  # a malformed response is a failed check, not a crash of the table
        checks.append(Check("unexpected error", False, f"{type(exc).__name__}: {exc}"))
    return checks


def http_call(base_url: str, timeout: float = 30.0) -> Call:
    def call(method: str, path: str, body: dict[str, Any] | None, token: str | None) -> tuple[int, Any]:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(base_url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status, raw = response.status, response.read()
        except urllib.error.HTTPError as err:
            status, raw = err.code, err.read()
        text = raw.decode("utf-8", "replace")
        try:
            return status, json.loads(text) if text else None
        except ValueError:
            return status, text

    return call


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def serve(workdir: Path, env: dict[str, str], startup_timeout: float = 20.0) -> Iterator[str]:
    """Run uvicorn on 127.0.0.1 until the block exits; yields the base URL once /health answers."""
    port = free_port()
    log = (workdir / "server.log").open("w+b")
    # The caller's own TT_* settings (a real model, the kill switch) must not leak into the smoke run.
    server_env = {k: v for k, v in os.environ.items() if not k.startswith("TT_")} | env
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "tonguetied.serve.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        env=server_env,
        cwd=workdir,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        base = f"http://127.0.0.1:{port}"
        call = http_call(base, timeout=2.0)
        deadline = time.monotonic() + startup_timeout
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with {proc.returncode}:\n{_tail(log)}")
            try:
                if call("GET", "/health", None, None)[0] == 200:
                    break
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise RuntimeError(f"server did not answer /health within {startup_timeout}s:\n{_tail(log)}")
            time.sleep(0.05)
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()


def _tail(log: Any, n: int = 2000) -> str:
    log.flush()
    log.seek(0)
    return log.read().decode("utf-8", "replace")[-n:]


def run(startup_timeout: float = 20.0) -> list[Check]:
    invite, admin = "smoke-" + secrets.token_hex(4), secrets.token_urlsafe(16)
    with tempfile.TemporaryDirectory(prefix="tt-smoke-") as tmp:
        env = {
            "TT_PRIMARY": "rules:",
            "TT_DB": str(Path(tmp) / "smoke.db"),
            "TT_INVITE_CODES": invite,
            "TT_ADMIN_TOKEN": admin,
            "TT_DAILY_SPEND_USD": "2",
            "TT_SESSION_DAILY_MESSAGES": "15",
        }
        try:
            with serve(Path(tmp), env, startup_timeout) as base:
                return run_flow(http_call(base), invite_code=invite, admin_token=admin)
        except RuntimeError as exc:
            return [Check("server start", False, str(exc))]


def table(checks: list[Check]) -> str:
    width = max((len(c.name) for c in checks), default=5)
    rows = [f"{'check':<{width}}  result", f"{'-' * width}  ------"]
    rows += [f"{c.name:<{width}}  {'pass' if c.ok else 'FAIL'}" + (f"  {c.detail}" if c.detail else "") for c in checks]
    passed = sum(c.ok for c in checks)
    rows.append(f"\n{passed}/{len(checks)} checks passed")
    return "\n".join(rows)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    p.add_argument("--startup-timeout", type=float, default=20.0)
    args = p.parse_args()
    checks = run(args.startup_timeout)
    print(table(checks))
    return 0 if checks and all(c.ok for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
