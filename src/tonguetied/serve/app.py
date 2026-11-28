"""The TongueTied agent service (FastAPI).

    uv run uvicorn tonguetied.serve.app:app --port 8080        # rules agent, no model, for local use
    TT_PRIMARY="openai:tonguetied-4b@http://gpu:8000/v1" TT_FALLBACK="anthropic:claude-haiku-5-5" ...

Configuration (environment):
- TT_PRIMARY / TT_FALLBACK: chat model specs (see `clients.chat_from_spec`); TT_FALLBACK is optional.
- TT_PRICES: JSON {"<spec>": [input, output]} in USD per million tokens, for the spend cap. Default: Claude Haiku
  5.5 at $0.10 / $0.50 and Claude Sonnet 5.5 at $2 / $10 (Anthropic's list prices on 2026-11-26), 0 otherwise.
- TT_DB: SQLite path (default tonguetied.db). TT_INVITE_CODES: comma-separated codes; empty = open (local only).
- TT_DAILY_SPEND_USD (default 2.0) and TT_SESSION_DAILY_MESSAGES (default 15): hard limits. Each turn reserves
  TT_TURN_ESTIMATE_USD (default: MAX_STEPS calls of ESTIMATE_TOKENS to every configured model at TT_PRICES) of the
  day's budget before any model call and settles it at the real cost afterwards, so concurrent turns cannot overrun.
- TT_RETENTION_DAYS (default 30): messages older than this are deleted at startup; 0 keeps everything.
- TT_KILL_SWITCH=1 (or true, yes, on) stops all model calls. TT_ADMIN_TOKEN guards /v1/metrics.

Every response carries the security headers below and every error is a JSON body {"error": "..."}; request bodies
over MAX_BODY_BYTES are refused before they are parsed. Nothing a user typed is ever logged.

A turn has its own time budget (the page gives up after 60 s): model calls get SERVE_CALL_TIMEOUT_S and one retry,
none starts after TURN_DEADLINE_S, and the request answers 503 at TURN_LIMIT_S even if a call is still running.
Serve with one worker process (see `store`).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import threading
import time
import traceback
import unicodedata
from collections.abc import AsyncIterator, Callable, Mapping
from concurrent.futures import Future
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool, field_validator
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from tonguetied.clients import chat_from_spec
from tonguetied.domains.railway.rules import ACTIVE_RULES
from tonguetied.serve.agent import MAX_STEPS, Model, Reply, Router, run_turn
from tonguetied.serve.redact import redact
from tonguetied.serve.store import Store, today

log = logging.getLogger(__name__)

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
STATIC_SUFFIXES = frozenset({".js", ".mjs", ".css", ".svg", ".png", ".webp", ".ico", ".woff2"})

MAX_MESSAGE_CHARS = 1000
MAX_INVITE_CHARS = 64
# 1000 characters are at most 12 000 bytes even when every one is a JSON-escaped surrogate pair.
MAX_BODY_BYTES = 16 * 1024
MAX_TOKEN_CHARS = 256

SERVE_CALL_TIMEOUT_S = 20.0
SERVE_ATTEMPTS = 2  # one retry
SERVE_MAX_BACKOFF_S = 2.0
TURN_DEADLINE_S = 35.0  # no model call starts after this
TURN_LIMIT_S = 50.0  # the request answers by then, under the page's 60 s
# One model call at its largest: system prompt, tool schemas and 12 history messages in, a reply out.
ESTIMATE_TOKENS = (4000, 1000)
DEFAULT_RETENTION_DAYS = 30.0

BASE_CSP = "default-src 'self'; base-uri 'none'; object-src 'none'; frame-ancestors 'none'; form-action 'self'"
SECURITY_HEADERS = {
    "content-security-policy": BASE_CSP,
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "x-frame-options": "DENY",
    "cross-origin-opener-policy": "same-origin",
    "cross-origin-resource-policy": "same-origin",
    "permissions-policy": "camera=(), microphone=(), geolocation=(), payment=()",
}
NO_STORE_PREFIXES = ("/v1/", "/health")
_KILL_VALUES = frozenset({"1", "true", "yes", "on"})
_INLINE = {
    "script": re.compile(r"<script(?![^>]*\bsrc\s*=)[^>]*>(.*?)</script\s*>", re.S | re.I),
    "style": re.compile(r"<style[^>]*>(.*?)</style\s*>", re.S | re.I),
}


class NewSession(BaseModel):
    # Strict: "yes", 1 or "true" are not consent.
    age_confirmed: StrictBool
    consent: StrictBool
    eval_opt_in: StrictBool = False
    invite_code: str | None = Field(default=None, max_length=MAX_INVITE_CHARS)

    @field_validator("invite_code")
    @classmethod
    def _code(cls, value: str | None) -> str | None:
        return (value or "").strip() or None


class NewMessage(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)

    @field_validator("text", mode="before")
    @classmethod
    def _strip(cls, value: Any) -> Any:
        # Before the length limits: padding does not count, and whitespace alone is empty.
        return value.strip() if isinstance(value, str) else value

    @field_validator("text")
    @classmethod
    def _text(cls, value: str) -> str:
        if any(unicodedata.category(c) == "Cc" and c not in "\n\r\t" for c in value):
            raise ValueError("text has control characters")
        return value


def _model(spec: str, prices: dict[str, tuple[float, float]]) -> Model:
    chat = chat_from_spec(spec, timeout=SERVE_CALL_TIMEOUT_S, attempts=SERVE_ATTEMPTS, max_backoff=SERVE_MAX_BACKOFF_S)
    return Model(name=spec.split("@")[0], chat=chat, price_per_mtok=prices.get(spec, (0.0, 0.0)))


def turn_estimate(router: Router) -> float:
    """A turn's cost at its largest: every step asks the primary and then the fallback."""
    i, o = ESTIMATE_TOKENS
    models = [m for m in (router.primary, router.fallback) if m is not None]
    return MAX_STEPS * sum((i * m.price_per_mtok[0] + o * m.price_per_mtok[1]) / 1_000_000 for m in models)


def within(seconds: float, work: Callable[[], Reply], late: Callable[[Future[Reply]], None]) -> Reply:
    """`work()` on its own thread, waited for at most `seconds`. On TimeoutError the thread runs on (no new model
    call starts after the turn deadline) and `late` gets its future once it ends."""
    future: Future[Reply] = Future()

    def run() -> None:
        try:
            future.set_result(work())
        except BaseException as exc:  # noqa: BLE001 - handed to the waiting request or to `late`
            future.set_exception(exc)

    threading.Thread(target=run, name="tt-turn", daemon=True).start()
    try:
        return future.result(timeout=seconds)
    except TimeoutError:
        future.add_done_callback(late)
        raise


def kill_switch_on(env: Any = os.environ) -> bool:
    return str(env.get("TT_KILL_SWITCH", "")).strip().lower() in _KILL_VALUES


def bearer(authorization: str | None) -> str:
    scheme, _, token = (authorization or "").strip().partition(" ")
    token = token.strip()
    return token if scheme.lower() == "bearer" and 0 < len(token) <= MAX_TOKEN_CHARS else ""


def same_secret(given: str, expected: str) -> bool:
    return bool(given and expected) and hmac.compare_digest(given.encode(), expected.encode())


def page_csp(html: str) -> str:
    """The page's CSP: BASE_CSP plus a hash for each inline <script> and <style> block, so no 'unsafe-inline'."""
    sources = {}
    for kind, pattern in _INLINE.items():
        hashes = (base64.b64encode(hashlib.sha256(m.encode()).digest()).decode() for m in pattern.findall(html))
        sources[kind] = " ".join(["'self'", *dict.fromkeys(f"'sha256-{h}'" for h in hashes)])
    return f"{BASE_CSP}; script-src {sources['script']}; style-src {sources['style']}"


def _seconds_to_tomorrow() -> str:
    now = datetime.now(UTC)
    midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return str(max(1, int((midnight - now).total_seconds())))


def _error(status_code: int, message: str, headers: Mapping[str, str] | None = None) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message}, headers=headers)


class _Static(StaticFiles):
    """Frontend assets only: no dotfiles, no HTML (the page is served at / with its own CSP), no traversal."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        parts = Path(path).parts
        if not parts or any(p.startswith(".") for p in parts) or Path(path).suffix.lower() not in STATIC_SUFFIXES:
            raise StarletteHTTPException(status.HTTP_404_NOT_FOUND)
        return await super().get_response(path, scope)


class _Guard:
    """Outermost ASGI layer: security headers on every response, the body size limit, and a JSON 500 that never
    carries a stack trace (the log gets the exception type and frames, not its message, which may quote input)."""

    def __init__(self, app: ASGIApp, max_body_bytes: int = MAX_BODY_BYTES) -> None:
        self.app, self.max_body_bytes = app, max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False
        no_store = scope["path"].startswith(NO_STORE_PREFIXES)

        async def send_secured(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                message.setdefault("headers", [])
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS.items():
                    headers.setdefault(name, value)
                if no_store:
                    headers["cache-control"] = "no-store"
                else:
                    headers.setdefault("cache-control", "no-cache")
            await send(message)

        try:
            length = Headers(scope=scope).get("content-length")
            if length is not None and not length.isdigit():
                await _error(status.HTTP_400_BAD_REQUEST, "invalid Content-Length")(scope, receive, send_secured)
                return
            if length is not None and int(length) > self.max_body_bytes:
                await self._too_large(scope, receive, send_secured)
                return
            # Buffer (at most max_body_bytes) so a chunked body without Content-Length is held to the same limit.
            chunks: list[bytes] = []
            size = 0
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                size += len(chunk)
                if size > self.max_body_bytes:
                    await self._too_large(scope, receive, send_secured)
                    return
                chunks.append(chunk)
                if not message.get("more_body", False):
                    break
            body = b"".join(chunks)
            replayed = False

            async def replay() -> Message:
                nonlocal replayed
                if replayed:
                    return await receive()
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}

            await self.app(scope, replay, send_secured)
        except Exception as exc:
            log.error(
                "unhandled %s on %s %s\n%s",
                type(exc).__name__,
                scope.get("method"),
                scope.get("path"),
                "".join(traceback.format_tb(exc.__traceback__)),
            )
            if not started:
                await _error(status.HTTP_500_INTERNAL_SERVER_ERROR, "internal error")(scope, receive, send_secured)

    async def _too_large(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = _error(status.HTTP_413_CONTENT_TOO_LARGE, f"request body is over {self.max_body_bytes} bytes")
        await response(scope, receive, send)


def create_app(
    *,
    router: Router | None = None,
    db: str | None = None,
    invite_codes: set[str] | None = None,
    daily_spend_usd: float | None = None,
    session_daily_messages: int | None = None,
    admin_token: str | None = None,
    turn_estimate_usd: float | None = None,
    retention_days: float | None = None,
    turn_deadline_s: float = TURN_DEADLINE_S,
    turn_limit_s: float = TURN_LIMIT_S,
) -> FastAPI:
    env = os.environ
    if router is None:
        prices = {**DEFAULT_PRICES, **{k: tuple(v) for k, v in json.loads(env.get("TT_PRICES", "{}")).items()}}
        primary = _model(env.get("TT_PRIMARY", "rules:"), prices)  # type: ignore[arg-type]
        fallback_spec = env.get("TT_FALLBACK", "")
        router = Router(primary, _model(fallback_spec, prices) if fallback_spec else None)  # type: ignore[arg-type]
    store = Store(db or env.get("TT_DB", "tonguetied.db"))
    codes = (
        invite_codes
        if invite_codes is not None
        else {c.strip() for c in env.get("TT_INVITE_CODES", "").split(",") if c.strip()}
    )
    cap = daily_spend_usd if daily_spend_usd is not None else float(env.get("TT_DAILY_SPEND_USD", "2.0"))
    quota = (
        session_daily_messages
        if session_daily_messages is not None
        else int(env.get("TT_SESSION_DAILY_MESSAGES", "15"))
    )
    admin = admin_token if admin_token is not None else env.get("TT_ADMIN_TOKEN", "")
    if turn_estimate_usd is not None:
        estimate = turn_estimate_usd
    elif env.get("TT_TURN_ESTIMATE_USD", "").strip():
        estimate = float(env["TT_TURN_ESTIMATE_USD"])
    else:
        estimate = turn_estimate(router)
    keep_days = (
        retention_days
        if retention_days is not None
        else float(env.get("TT_RETENTION_DAYS", "").strip() or DEFAULT_RETENTION_DAYS)
    )
    if keep_days > 0:
        purged = store.purge_older_than(keep_days)
        log.info("retention %g days: purged %s", keep_days, purged)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        store.close()

    app = FastAPI(title="TongueTied", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.store = store
    app.add_middleware(_Guard)
    app.mount("/static", _Static(directory=STATIC, check_dir=False), name="static")

    def invited(code: str | None) -> bool:
        if not codes:
            return True
        ok = False
        for known in codes:  # no early exit: every code is compared
            ok |= same_secret(code or "", known)
        return ok

    def authorized(session_id: str, authorization: Annotated[str | None, Header()] = None) -> str:
        """The session id, once the bearer token matches it.

        A missing or wrong token, an unknown or deleted session and another session's id all get the same 401, so
        the API never tells a caller whether some other session exists. Runs before the body is validated.
        """
        token = bearer(authorization)
        if not token or len(session_id) > MAX_TOKEN_CHARS or not store.check_token(session_id, token):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED, "unknown session or token", headers={"WWW-Authenticate": "Bearer"}
            )
        return session_id

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(exc.status_code, str(exc.detail), headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Field paths and messages only: pydantic's "input" would echo what the user typed.
        fields = [
            {"field": ".".join(str(p) for p in e.get("loc", ())[1:]) or "body", "msg": str(e.get("msg", ""))}
            for e in exc.errors()
        ]
        first = f"{fields[0]['field']}: {fields[0]['msg']}" if fields else "invalid request"
        return JSONResponse(status_code=422, content={"error": first, "fields": fields})

    @app.get("/")
    def index() -> HTMLResponse:
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(html, headers={"Content-Security-Policy": page_csp(html)})

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "kill_switch": kill_switch_on(env),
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
        if not invited(body.invite_code):
            raise HTTPException(status.HTTP_403_FORBIDDEN, "invite code needed")
        session_id, token = secrets.token_urlsafe(12), secrets.token_urlsafe(24)
        store.create_session(session_id, token, NOTICE_VERSION, body.eval_opt_in)
        return {"session_id": session_id, "token": token, "notice_version": NOTICE_VERSION}

    def settle_late(reservation: int) -> Callable[[Future[Reply]], None]:
        def settle(future: Future[Reply]) -> None:
            # A turn the request stopped waiting for: charge what it really spent (the estimate if it failed).
            exc = future.exception()
            try:
                store.settle_spend(reservation, estimate if exc is not None else future.result().cost_usd)
            except Exception as err:  # the store may be closed by now
                log.warning("could not settle a late turn: %s", type(err).__name__)

        return settle

    # `= Depends(...)`, not Annotated: with postponed annotations FastAPI cannot resolve a local in the annotation.
    @app.post("/v1/sessions/{session_id}/messages")
    def message(body: NewMessage, session_id: str = Depends(authorized)) -> dict[str, Any]:
        # Every refusal below happens before the model is called and before a quota slot is taken.
        if store.notice_version(session_id) != NOTICE_VERSION:
            raise HTTPException(status.HTTP_409_CONFLICT, "notice changed")
        if kill_switch_on(env):
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "the service is paused")
        reservation = store.try_reserve_spend(estimate, cap)
        if reservation is None:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "today's budget is used up; try tomorrow",
                headers={"Retry-After": _seconds_to_tomorrow()},
            )
        cost = estimate  # charged when the turn fails without saying what it spent
        handed_off = False
        try:
            if not store.try_reserve_user_message(session_id, quota):
                cost = 0.0
                raise HTTPException(
                    status.HTTP_429_TOO_MANY_REQUESTS,
                    f"limit of {quota} messages a day reached",
                    headers={"Retry-After": _seconds_to_tomorrow()},
                )
            text = redact(body.text)
            history = store.history(session_id)
            deadline = time.monotonic() + turn_deadline_s
            try:
                reply = within(
                    turn_limit_s, lambda: run_turn(router, history, text, deadline), settle_late(reservation)
                )
            except TimeoutError:
                handed_off = True
                log.warning("model turn passed %gs", turn_limit_s)
                raise HTTPException(
                    status.HTTP_503_SERVICE_UNAVAILABLE, "the model took too long; try again in a moment"
                ) from None
            except Exception as exc:
                log.warning("model turn failed: %s", type(exc).__name__)
                raise HTTPException(
                    status.HTTP_503_SERVICE_UNAVAILABLE, "the model is unavailable; try again in a moment"
                ) from None
            cost = reply.cost_usd
            usage = reply.usage  # counts a rejected primary turn too
            store.add_message(session_id, "user", text)
            store.add_message(
                session_id,
                "assistant",
                reply.text,
                model=reply.model,
                latency_ms=reply.latency_ms,
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                cost_usd=reply.cost_usd,
                fell_back=reply.fell_back,
                flags=reply.flags,
            )
        finally:
            if not handed_off:
                store.settle_spend(reservation, cost)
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
    def delete(session_id: str = Depends(authorized)) -> None:
        store.delete_session(session_id)

    @app.get("/v1/metrics")
    def metrics(
        authorization: Annotated[str | None, Header()] = None,
        day: Annotated[str | None, Query(pattern=r"^\d{4}-\d{2}-\d{2}$")] = None,
    ) -> dict[str, Any]:
        if not same_secret(bearer(authorization), admin):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED, "admin token needed", headers={"WWW-Authenticate": "Bearer"}
            )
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
