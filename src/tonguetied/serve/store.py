"""SQLite storage for sessions, redacted messages and usage. Only redacted text is ever written."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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


def today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Store:
    def __init__(self, path: Path | str) -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(SCHEMA)

    def create_session(self, session_id: str, token: str, notice_version: str, eval_opt_in: bool) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO sessions VALUES (?, ?, ?, ?, ?)",
                (session_id, token_hash(token), time.time(), notice_version, int(eval_opt_in)),
            )

    def check_token(self, session_id: str, token: str) -> bool:
        with self._lock:
            row = self._db.execute("SELECT token_sha256 FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return row is not None and row[0] == token_hash(token)

    def delete_session(self, session_id: str) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            self._db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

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

    def user_messages_today(self, session_id: str) -> int:
        with self._lock:
            (n,) = self._db.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id = ? AND role = 'user' AND day = ?",
                (session_id, today()),
            ).fetchone()
        return int(n)

    def spend_today(self) -> float:
        with self._lock:
            (total,) = self._db.execute(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM messages WHERE day = ?", (today(),)
            ).fetchone()
        return float(total)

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
