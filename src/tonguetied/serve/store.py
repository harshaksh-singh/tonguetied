"""SQLite storage for sessions, redacted messages and usage. Only redacted text is ever written.

Serve with a single worker process. One `Store` holds one connection behind a lock; the quota and spend reservations
use IMMEDIATE transactions and so stay correct across processes, but deletion also needs the WAL checkpointed, and a
reader in another process can hold that up (see `delete_session`).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    token_sha256 TEXT NOT NULL,
    created_at REAL NOT NULL,
    notice_version TEXT NOT NULL,
    eval_opt_in INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    day TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    model TEXT,
    latency_ms INTEGER,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cost_usd REAL,
    fell_back INTEGER,
    flags TEXT
);
CREATE INDEX IF NOT EXISTS messages_session ON messages(session_id);
CREATE INDEX IF NOT EXISTS messages_day ON messages(day);
"""

# Reservations are counted apart from messages so a turn that fails after passing the quota still uses it up.
SCHEMA_V2 = """
CREATE TABLE IF NOT EXISTS quota_usage (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    day TEXT NOT NULL,
    user_messages INTEGER NOT NULL,
    PRIMARY KEY (session_id, day)
);
"""

# The day's spend, apart from messages: deleting a session must not give its cost back to the cap, and a turn holds
# a reservation (cost_usd NULL, reserved_usd counted) from before its model calls until it is settled. No session id,
# so nothing here is personal. Costs already on messages are carried over.
SCHEMA_V3 = """
CREATE TABLE IF NOT EXISTS spend (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL,
    created_at REAL NOT NULL,
    reserved_usd REAL NOT NULL,
    cost_usd REAL
);
CREATE INDEX IF NOT EXISTS spend_day ON spend(day);
INSERT INTO spend (day, created_at, reserved_usd, cost_usd)
    SELECT day, created_at, cost_usd, cost_usd FROM messages WHERE cost_usd > 0
"""

# Forward-only: MIGRATIONS[i] takes a database from version i to i + 1. Never edit a released entry; append one.
# v1 is idempotent (IF NOT EXISTS), so a file made before schema_version existed is adopted as v1 and moved on.
MIGRATIONS: tuple[str, ...] = (SCHEMA, SCHEMA_V2, SCHEMA_V3)
SCHEMA_VERSION = len(MIGRATIONS)

# Every table holding per-session rows; delete_session and session_row_count go through this list.
SESSION_TABLES: tuple[tuple[str, str], ...] = (
    ("messages", "session_id"),
    ("quota_usage", "session_id"),
    ("sessions", "id"),
)

# A young session with no messages yet is not orphaned; it is about to be used.
ORPHANS = (
    "SELECT id FROM sessions s WHERE created_at < ? AND NOT EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id)"
)

BUSY_TIMEOUT_MS = 5000
CHECKPOINT_BUSY_MS = 250
CHECKPOINT_ATTEMPTS = 3
CHECKPOINT_PAUSE_S = 0.05
DAY_SECONDS = 86400
SPEND_EPSILON = 1e-9  # float sums of estimates must not refuse the reservation that exactly fills the cap

log = logging.getLogger(__name__)


def today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _statements(script: str) -> list[str]:
    return [s.strip() for s in script.split(";") if s.strip()]


class Store:
    def __init__(self, path: Path | str) -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, timeout=BUSY_TIMEOUT_MS / 1000)
        self._db.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA foreign_keys = ON")
        # Self-serve deletion should not leave the text readable in freed pages.
        self._db.execute("PRAGMA secure_delete = ON")
        self._closed = False
        try:
            self._migrate()
        except BaseException:
            self._db.close()
            raise

    def _migrate(self) -> None:
        with self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS schema_version "
                "(id INTEGER PRIMARY KEY CHECK (id = 1), version INTEGER NOT NULL, applied_at REAL NOT NULL)"
            )
        with self._db:
            # IMMEDIATE so two processes opening the same file cannot both run a migration.
            self._db.execute("BEGIN IMMEDIATE")
            row = self._db.execute("SELECT version FROM schema_version WHERE id = 1").fetchone()
            current = int(row[0]) if row else 0
            if current > SCHEMA_VERSION:
                raise RuntimeError(f"database schema v{current} is newer than this code (v{SCHEMA_VERSION})")
            for version in range(current, SCHEMA_VERSION):
                for statement in _statements(MIGRATIONS[version]):
                    self._db.execute(statement)
            if current != SCHEMA_VERSION:
                self._db.execute(
                    "INSERT OR REPLACE INTO schema_version (id, version, applied_at) VALUES (1, ?, ?)",
                    (SCHEMA_VERSION, time.time()),
                )

    def schema_version(self) -> int:
        with self._lock:
            (version,) = self._db.execute("SELECT version FROM schema_version WHERE id = 1").fetchone()
        return int(version)

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._db.close()
                self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

    def create_session(self, session_id: str, token: str, notice_version: str, eval_opt_in: bool) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO sessions VALUES (?, ?, ?, ?, ?)",
                (session_id, token_hash(token), time.time(), notice_version, int(eval_opt_in)),
            )

    def check_token(self, session_id: str, token: str) -> bool:
        with self._lock:
            row = self._db.execute("SELECT token_sha256 FROM sessions WHERE id = ?", (session_id,)).fetchone()
        # Compared even for an unknown id, in constant time, so timing says nothing about the stored hash.
        same = hmac.compare_digest(row[0] if row else "0" * 64, token_hash(token))
        return row is not None and same

    def notice_version(self, session_id: str) -> str | None:
        """The notice version the session agreed to; None for an unknown session."""
        with self._lock:
            row = self._db.execute("SELECT notice_version FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return None if row is None else str(row[0])

    def _session_rows(self, session_id: str) -> int:
        return sum(
            self._db.execute(f"SELECT COUNT(*) FROM {table} WHERE {column} = ?", (session_id,)).fetchone()[0]
            for table, column in SESSION_TABLES
        )

    def session_row_count(self, session_id: str) -> int:
        """Rows in every table that belong to the session; 0 after delete_session."""
        with self._lock:
            return int(self._session_rows(session_id))

    def delete_session(self, session_id: str) -> None:
        """Delete every row of the session, then checkpoint and truncate the WAL, whose old frames still hold the
        deleted text. A reader on another connection (another process: serve with one worker) can block the
        checkpoint; it is retried briefly, then a warning is logged and the frames go at the next checkpoint."""
        with self._lock, self._db:
            for table, column in SESSION_TABLES:
                self._db.execute(f"DELETE FROM {table} WHERE {column} = ?", (session_id,))
            left = self._session_rows(session_id)
            if left:
                raise RuntimeError(f"delete_session left {left} rows")
        self._checkpoint("delete_session")

    def _checkpoint_once(self) -> tuple[int, int, int]:
        with self._lock:
            self._db.execute(f"PRAGMA busy_timeout = {CHECKPOINT_BUSY_MS}")
            try:
                busy, frames, done = self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            finally:
                self._db.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        return int(busy), int(frames), int(done)

    def _checkpoint(self, after: str) -> bool:
        """Checkpoint and truncate the WAL; True once every frame was copied back. The lock is released between
        attempts so other requests are not held up."""
        result = (0, 0, 0)
        for attempt in range(CHECKPOINT_ATTEMPTS):
            if attempt:
                time.sleep(CHECKPOINT_PAUSE_S)
            result = self._checkpoint_once()
            busy, frames, done = result
            if not busy and frames == done:
                return True
        log.warning("WAL checkpoint after %s incomplete: busy=%d log=%d checkpointed=%d", after, *result)
        return False

    def add_message(self, session_id: str, role: str, content: str, **meta: Any) -> None:
        flags = meta.pop("flags", None)
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO messages (session_id, created_at, day, role, content, model, latency_ms, input_tokens, "
                "output_tokens, cost_usd, fell_back, flags) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    time.time(),
                    today(),
                    role,
                    content,
                    meta.get("model"),
                    meta.get("latency_ms"),
                    meta.get("input_tokens"),
                    meta.get("output_tokens"),
                    meta.get("cost_usd"),
                    None if meta.get("fell_back") is None else int(meta["fell_back"]),
                    None if flags is None else json.dumps(flags),
                ),
            )

    def history(self, session_id: str, limit: int = 12) -> list[dict[str, Any]]:
        """The session's last messages (redacted), oldest first, as chat messages."""
        with self._lock:
            rows = self._db.execute(
                "SELECT role, content FROM messages WHERE session_id = ? AND role IN ('user', 'assistant') "
                "ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [{"role": r, "content": c} for r, c in reversed(rows)]

    def _used_today(self, session_id: str, day: str) -> int:
        (n,) = self._db.execute(
            "SELECT MAX((SELECT COUNT(*) FROM messages WHERE session_id = ?1 AND role = 'user' AND day = ?2), "
            "COALESCE((SELECT user_messages FROM quota_usage WHERE session_id = ?1 AND day = ?2), 0))",
            (session_id, day),
        ).fetchone()
        return int(n)

    def user_messages_today(self, session_id: str) -> int:
        """User messages counted against today's quota: stored ones, or reservations if more were made."""
        with self._lock:
            return self._used_today(session_id, today())

    def try_reserve_user_message(self, session_id: str, limit: int) -> bool:
        """Take one of the session's `limit` messages for today; False once they are used up.

        The check and the increment share one IMMEDIATE transaction, so concurrent requests (other threads or other
        processes on the same file) cannot both take the last slot.
        """
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            day = today()
            used = self._used_today(session_id, day)
            if used >= limit:
                return False
            self._db.execute(
                "INSERT INTO quota_usage (session_id, day, user_messages) VALUES (?, ?, ?) "
                "ON CONFLICT (session_id, day) DO UPDATE SET user_messages = excluded.user_messages",
                (session_id, day, used + 1),
            )
            return True

    def purge_older_than(self, days: float, now: float | None = None) -> dict[str, int]:
        """Delete messages older than `days`, then sessions that old with nothing left. Returns rows deleted."""
        if days < 0:
            raise ValueError("days must be >= 0")
        cutoff = (time.time() if now is None else now) - days * DAY_SECONDS
        cutoff_day = datetime.fromtimestamp(cutoff, UTC).strftime("%Y-%m-%d")
        with self._lock, self._db:
            messages = self._db.execute("DELETE FROM messages WHERE created_at < ?", (cutoff,)).rowcount
            usage = self._db.execute("DELETE FROM quota_usage WHERE day < ?", (cutoff_day,)).rowcount
            usage += self._db.execute(f"DELETE FROM quota_usage WHERE session_id IN ({ORPHANS})", (cutoff,)).rowcount
            sessions = self._db.execute(f"DELETE FROM sessions WHERE id IN ({ORPHANS})", (cutoff,)).rowcount
        self._checkpoint("purge_older_than")
        return {"messages": messages, "sessions": sessions, "quota_usage": usage}

    def export_eval_opt_in(self) -> Iterator[dict[str, Any]]:
        """Sessions whose owner opted in to eval use, with their (already redacted) messages, oldest first."""
        with self._lock:
            ids = [
                r[0]
                for r in self._db.execute(
                    "SELECT id FROM sessions WHERE eval_opt_in = 1 ORDER BY created_at, id"
                ).fetchall()
            ]
        for session_id in ids:
            with self._lock:
                # Re-read under the lock: the session may have been deleted or purged since the id list was taken.
                session = self._db.execute(
                    "SELECT created_at, notice_version FROM sessions WHERE id = ? AND eval_opt_in = 1", (session_id,)
                ).fetchone()
                rows = self._db.execute(
                    "SELECT created_at, day, role, content, model, flags FROM messages WHERE session_id = ? "
                    "ORDER BY id",
                    (session_id,),
                ).fetchall()
            if session is None:
                continue
            yield {
                "session_id": session_id,
                "created_at": session[0],
                "notice_version": session[1],
                "messages": [
                    {
                        "created_at": r[0],
                        "day": r[1],
                        "role": r[2],
                        "content": r[3],
                        "model": r[4],
                        "flags": json.loads(r[5]) if r[5] else {},
                    }
                    for r in rows
                ],
            }

    def _committed(self, day: str) -> float:
        (total,) = self._db.execute(
            "SELECT COALESCE(SUM(COALESCE(cost_usd, reserved_usd)), 0) FROM spend WHERE day = ?", (day,)
        ).fetchone()
        return float(total)

    def spend_today(self) -> float:
        """Today's spend as the cap counts it: settled turns at their real cost, open reservations at their estimate.
        A deleted session's cost stays counted."""
        with self._lock:
            return self._committed(today())

    def try_reserve_spend(self, estimate_usd: float, cap_usd: float) -> int | None:
        """Reserve `estimate_usd` of today's `cap_usd` for one turn; the reservation id, or None when it does not fit
        (and always once the cap is reached, even for a free turn).

        The sum and the insert share one IMMEDIATE transaction, so concurrent turns (threads or processes) cannot
        all pass a check made before any of them has spent. Settle the id with `settle_spend` once the turn's cost
        is known; until then it counts at the estimate (also if the process dies mid-turn).
        """
        estimate = max(0.0, float(estimate_usd))
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            day = today()
            committed = self._committed(day)
            if committed >= cap_usd or committed + estimate > cap_usd + SPEND_EPSILON:
                return None
            cursor = self._db.execute(
                "INSERT INTO spend (day, created_at, reserved_usd, cost_usd) VALUES (?, ?, ?, NULL)",
                (day, time.time(), estimate),
            )
            return int(cursor.lastrowid or 0)

    def settle_spend(self, reservation: int, cost_usd: float) -> None:
        """Replace a reservation's estimate with what the turn really cost (0 when no model was called)."""
        with self._lock, self._db:
            self._db.execute("UPDATE spend SET cost_usd = ? WHERE id = ?", (max(0.0, float(cost_usd)), reservation))

    def assistant_rows(self, day: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT latency_ms, fell_back, flags, cost_usd, model FROM messages WHERE role = 'assistant'"
        args: tuple[Any, ...] = ()
        if day:
            query += " AND day = ?"
            args = (day,)
        with self._lock:
            rows = self._db.execute(query, args).fetchall()
        return [
            {
                "latency_ms": r[0],
                "fell_back": bool(r[1]),
                "flags": json.loads(r[2]) if r[2] else {},
                "cost_usd": r[3] or 0.0,
                "model": r[4],
            }
            for r in rows
        ]

    def counts(self) -> dict[str, int]:
        with self._lock:
            (sessions,) = self._db.execute("SELECT COUNT(*) FROM sessions").fetchone()
            (users,) = self._db.execute(
                "SELECT COUNT(DISTINCT session_id) FROM messages WHERE role = 'user'"
            ).fetchone()
        return {"sessions": int(sessions), "activated_sessions": int(users)}
