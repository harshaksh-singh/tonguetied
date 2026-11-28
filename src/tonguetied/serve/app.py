"""The TongueTied agent service (FastAPI).

    uv run uvicorn tonguetied.serve.app:app --port 8080        # rules agent, no model, for local use
    TT_PRIMARY="openai:tonguetied-4b@http://gpu:8000/v1" TT_FALLBACK="anthropic:claude-haiku-5-5" ...

Configuration (environment):
- TT_PRIMARY / TT_FALLBACK: chat model specs (see `clients.chat_from_spec`); TT_FALLBACK is optional.
- TT_PRICES: JSON {"<spec>": [input, output]} in USD per million tokens, for the spend cap. Default: Claude Haiku
  5.5 at $0.10 / $0.50 and Claude Sonnet 5.5 at $2 / $10 (Anthropic's list prices on 2026-11-26), 0 otherwise.
- TT_DB: SQLite path (default tonguetied.db). TT_INVITE_CODES: comma-separated codes; empty = open (local only).
- TT_DAILY_SPEND_USD (default 2.0) and TT_SESSION_DAILY_MESSAGES (default 15): hard limits.
- TT_KILL_SWITCH=1 stops all model calls. TT_ADMIN_TOKEN guards /v1/metrics.
"""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request, status
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from tonguetied.clients import chat_from_spec
from tonguetied.domains.railway.rules import ACTIVE_RULES
from tonguetied.serve.agent import Model, Router, run_turn
from tonguetied.serve.redact import redact
from tonguetied.serve.store import Store, today

NOTICE_VERSION = "2026-11-28"
NOTICE = {
    "version": NOTICE_VERSION,
    "summary": (
        "TongueTied is an unofficial refund calculator for Indian Railways tickets. It is not affiliated with Indian "
        "Railways or IRCTC, and its figures are estimates from a rules table that may be out of date: check the "
        "official refund before you rely on it."
    ),
    "data": [
        "You must be 18 or older.",
        "Your messages are sent to the AI model providers that power this service, which may process them outside "
        "India.",
        "Phone numbers, emails, PNRs and ID-like numbers are removed before anything is stored.",
        "Your redacted messages are kept so the service works and to measure its quality; you can delete them at "
        "any time.",
        "Using your conversations to evaluate or improve the model is a separate choice, off unless you turn it on.",
        "Never share a PNR, payment details or an identity number: the service does not need them.",
    ],
    "rules_version": ACTIVE_RULES.version,
    "rules_verified": ACTIVE_RULES.verified,
}

DEFAULT_PRICES = {"anthropic:claude-haiku-5-5": (0.10, 0.50), "anthropic:claude-sonnet-5-5": (2.0, 10.0)}
STATIC = Path(__file__).parent / "static"


class NewSession(BaseModel):
    age_confirmed: bool
    consent: bool
    eval_opt_in: bool = False
    invite_code: str | None = Field(default=None, max_length=64)


class NewMessage(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


def _model(spec: str, prices: dict[str, tuple[float, float]]) -> Model:
    return Model(name=spec.split("@")[0], chat=chat_from_spec(spec), price_per_mtok=prices.get(spec, (0.0, 0.0)))


def create_app(
    *,
    router: Router | None = None,
    db: str | None = None,
    invite_codes: set[str] | None = None,
    daily_spend_usd: float | None = None,
    session_daily_messages: int | None = None,
    admin_token: str | None = None,
) -> FastAPI:
    env = os.environ
    if router is None:
        prices = {**DEFAULT_PRICES, **{k: tuple(v) for k, v in json.loads(env.get("TT_PRICES", "{}")).items()}}
        primary = _model(env.get("TT_PRIMARY", "rules:"), prices)  # type: ignore[arg-type]
        fallback_spec = env.get("TT_FALLBACK", "")
        router = Router(primary, _model(fallback_spec, prices) if fallback_spec else None)  # type: ignore[arg-type]
    store = Store(db or env.get("TT_DB", "tonguetied.db"))
    codes = invite_codes if invite_codes is not None else {c for c in env.get("TT_INVITE_CODES", "").split(",") if c}
    cap = daily_spend_usd if daily_spend_usd is not None else float(env.get("TT_DAILY_SPEND_USD", "2.0"))
    quota = (
        session_daily_messages
        if session_daily_messages is not None
        else int(env.get("TT_SESSION_DAILY_MESSAGES", "15"))
    )
    admin = admin_token if admin_token is not None else env.get("TT_ADMIN_TOKEN", "")

    app = FastAPI(title="TongueTied", docs_url=None, redoc_url=None, openapi_url=None)

    def authorize(session_id: str, authorization: str | None) -> None:
        token = (authorization or "").removeprefix("Bearer ").strip()
        if not token or not store.check_token(session_id, token):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "unknown session or token")

    @app.exception_handler(HTTPException)
    async def _http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "kill_switch": env.get("TT_KILL_SWITCH") == "1",
            "primary": router.primary.name,
            "fallback": router.fallback.name if router.fallback else None,
        }

    @app.get("/v1/notice")
    def notice() -> dict[str, Any]:
        return NOTICE

    @app.post("/v1/sessions", status_code=status.HTTP_201_CREATED)
    def new_session(body: NewSession) -> dict[str, Any]:
        if not (body.age_confirmed and body.consent):
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "you must be 18 or older and accept the notice")
        if codes and body.invite_code not in codes:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "invite code needed")
        session_id, token = secrets.token_urlsafe(12), secrets.token_urlsafe(24)
        store.create_session(session_id, token, NOTICE_VERSION, body.eval_opt_in)
        return {"session_id": session_id, "token": token, "notice_version": NOTICE_VERSION}

    @app.post("/v1/sessions/{session_id}/messages")
    def message(session_id: str, body: NewMessage, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        authorize(session_id, authorization)
        if env.get("TT_KILL_SWITCH") == "1":
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "the service is paused")
        if store.spend_today() >= cap:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "today's budget is used up; try tomorrow")
        if store.user_messages_today(session_id) >= quota:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, f"limit of {quota} messages a day reached")
        text = redact(body.text)
        history = store.history(session_id)
        reply = run_turn(router, history, text)
        store.add_message(session_id, "user", text)
        store.add_message(
            session_id,
            "assistant",
            reply.text,
            model=reply.model,
            latency_ms=reply.latency_ms,
            input_tokens=sum(s.turn.usage.get("input_tokens", 0) for s in reply.steps),
            output_tokens=sum(s.turn.usage.get("output_tokens", 0) for s in reply.steps),
            cost_usd=reply.cost_usd,
            fell_back=reply.fell_back,
            flags=reply.flags,
        )
        return {
            "reply": reply.text,
            "lang": reply.lang,
            "tool_calls": reply.tool_calls,
            "model": reply.model,
            "fell_back": reply.fell_back,
            "latency_ms": reply.latency_ms,
            "unofficial_estimate": not ACTIVE_RULES.verified,
        }

    @app.delete("/v1/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete(session_id: str, authorization: str | None = Header(default=None)) -> None:
        authorize(session_id, authorization)
        store.delete_session(session_id)

    @app.get("/v1/metrics")
    def metrics(authorization: str | None = Header(default=None), day: str | None = None) -> dict[str, Any]:
        if not admin or (authorization or "").removeprefix("Bearer ").strip() != admin:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "admin token needed")
        rows = store.assistant_rows(day)
        latencies = sorted(r["latency_ms"] for r in rows if r["latency_ms"] is not None)

        def pct(q: float) -> int | None:
            return latencies[min(len(latencies) - 1, int(q * len(latencies)))] if latencies else None

        n = len(rows)
        flag_names = sorted({k for r in rows for k in r["flags"]})
        return {
            **store.counts(),
            "replies": n,
            "latency_ms": {"p50": pct(0.5), "p95": pct(0.95), "n": len(latencies)},
            "fallback_rate": round(sum(r["fell_back"] for r in rows) / n, 4) if n else None,
            "flag_rates": {f: round(sum(bool(r["flags"].get(f)) for r in rows) / n, 4) for f in flag_names}
            if n
            else {},
            "spend_usd": {
                "total": round(sum(r["cost_usd"] for r in rows), 4),
                "today": round(store.spend_today(), 4),
                "day": today(),
                "cap": cap,
            },
        }

    return app


def __getattr__(name: str) -> Any:  # `uvicorn tonguetied.serve.app:app` builds the app on first access
    if name == "app":
        return create_app()
    raise AttributeError(name)
