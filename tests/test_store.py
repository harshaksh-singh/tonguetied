import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from tonguetied.serve import store as store_module
from tonguetied.serve.store import SCHEMA, SCHEMA_V2, SCHEMA_VERSION, Store, today

DAY = 86400


def session_tables(path: Path) -> dict[str, str]:
    """Every table with a per-session column, found from the file itself so a new table cannot be missed."""
    db = sqlite3.connect(path)
    try:
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        found = {}
        for t in tables:
            cols = [r[1] for r in db.execute(f"PRAGMA table_info({t})")]
            if "session_id" in cols:
                found[t] = "session_id"
        found["sessions"] = "id"
        return found
    finally:
        db.close()


def rows_for(path: Path, session_id: str) -> int:
    db = sqlite3.connect(path)
    try:
        return sum(
            db.execute(f"SELECT COUNT(*) FROM {t} WHERE {c} = ?", (session_id,)).fetchone()[0]
            for t, c in session_tables(path).items()
        )
    finally:
        db.close()


def test_pre_existing_v1_file_is_migrated_and_keeps_data(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript(SCHEMA)
    old.execute("INSERT INTO sessions VALUES ('s1', ?, ?, 'n1', 1)", ("x" * 64, time.time()))
    old.execute(
        "INSERT INTO messages (session_id, created_at, day, role, content) VALUES ('s1', ?, ?, 'user', 'namaste')",
        (time.time(), today()),
    )
    old.commit()
    old.close()

    with Store(path) as store:
        assert store.schema_version() == SCHEMA_VERSION == 3
        assert store.history("s1") == [{"role": "user", "content": "namaste"}]
        assert store.user_messages_today("s1") == 1
        assert store.try_reserve_user_message("s1", 2) is True
        assert store.try_reserve_user_message("s1", 2) is False

    with Store(path) as again:  # reopening a current file is a no-op
        assert again.schema_version() == SCHEMA_VERSION
        assert again.user_messages_today("s1") == 2
    db = sqlite3.connect(path)
    assert db.execute("SELECT COUNT(*) FROM schema_version").fetchone() == (1,)
    db.close()


def test_newer_schema_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    Store(path).close()
    db = sqlite3.connect(path)
    db.execute("UPDATE schema_version SET version = ?", (SCHEMA_VERSION + 1,))
    db.commit()
    db.close()
    with pytest.raises(RuntimeError, match="newer"):
        Store(path)


def test_wal_mode_and_busy_timeout(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    with Store(path):
        db = sqlite3.connect(path)
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)  # persistent, seen by other connections
        db.close()
    store = Store(path)
    assert store._db.execute("PRAGMA busy_timeout").fetchone() == (5000,)
    store.close()
    store.close()  # idempotent
    with pytest.raises(sqlite3.ProgrammingError):
        store.counts()


@pytest.mark.parametrize("shared", [True, False])
def test_concurrent_reservations_admit_exactly_the_limit(tmp_path: Path, shared: bool) -> None:
    path, limit, workers = tmp_path / "t.db", 5, 24
    base = Store(path)
    base.create_session("s", "tok", "n1", False)
    # shared: one Store across threads (one process); otherwise one connection per thread, like several workers.
    stores = [base] * workers if shared else [Store(path) for _ in range(workers)]
    barrier = threading.Barrier(workers)
    results: list[bool] = []
    errors: list[BaseException] = []

    def go(store: Store) -> None:
        try:
            barrier.wait()
            results.append(store.try_reserve_user_message("s", limit))
        except BaseException as e:  # noqa: BLE001 - surfaced by the assertion below
            errors.append(e)

    threads = [threading.Thread(target=go, args=(s,)) for s in stores]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert sorted(results) == [False] * (workers - limit) + [True] * limit
    assert base.user_messages_today("s") == limit
    for s in set(stores):
        s.close()


def test_reservation_counts_stored_messages_and_user_messages_today_still_works(tmp_path: Path) -> None:
    with Store(tmp_path / "t.db") as store:
        store.create_session("s", "tok", "n1", False)
        store.add_message("s", "user", "a")
        store.add_message("s", "assistant", "b")
        assert store.user_messages_today("s") == 1
        assert store.try_reserve_user_message("s", 2) is True  # 1 stored + this one
        store.add_message("s", "user", "c")
        assert store.user_messages_today("s") == 2
        assert store.try_reserve_user_message("s", 2) is False
        assert store.try_reserve_user_message("s", 3) is True


def test_purge_removes_old_messages_and_orphaned_sessions_only(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    with Store(path) as store:
        for sid in ("old", "mixed", "fresh_empty", "old_empty"):
            store.create_session(sid, "tok", "n1", True)
        store.add_message("old", "user", "gone")
        store.add_message("mixed", "user", "gone too")
        store.try_reserve_user_message("old", 5)
        db = sqlite3.connect(path)
        then = time.time() - 40 * DAY
        db.execute("UPDATE messages SET created_at = ?", (then,))
        db.execute("UPDATE sessions SET created_at = ? WHERE id != 'fresh_empty'", (then,))
        db.commit()
        db.close()
        store.add_message("mixed", "user", "kept")

        assert store.purge_older_than(30) == {"messages": 2, "sessions": 2, "quota_usage": 1}
        assert rows_for(path, "old") == 0
        assert rows_for(path, "old_empty") == 0
        assert store.history("mixed") == [{"role": "user", "content": "kept"}]
        assert store.check_token("fresh_empty", "tok")
        assert store.purge_older_than(30) == {"messages": 0, "sessions": 0, "quota_usage": 0}
        with pytest.raises(ValueError):
            store.purge_older_than(-1)


def test_delete_session_removes_every_row(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    with Store(path) as store:
        for sid in ("a", "b"):
            store.create_session(sid, "tok", "n1", True)
            store.add_message(sid, "user", f"hi {sid}", flags={"x": True})
            store.add_message(sid, "assistant", "ok", model="m", cost_usd=0.01)
            store.try_reserve_user_message(sid, 5)
        assert set(session_tables(path)) == {"sessions", "messages", "quota_usage"}
        assert rows_for(path, "a") == store.session_row_count("a") == 4
        store.delete_session("a")
        assert rows_for(path, "a") == store.session_row_count("a") == 0
        assert not store.check_token("a", "tok")
        assert rows_for(path, "b") == 4
        store.delete_session("missing")  # no-op
    wal = path.with_name(path.name + "-wal")
    assert not wal.exists() or b"hi a" not in wal.read_bytes()
    assert b"hi a" not in path.read_bytes()


def test_export_yields_only_opted_in_sessions(tmp_path: Path) -> None:
    with Store(tmp_path / "t.db") as store:
        store.create_session("in", "tok", "n1", True)
        store.create_session("out", "tok", "n1", False)
        store.create_session("in_deleted", "tok", "n1", True)
        store.add_message("in", "user", "PNR [pnr] ka refund", flags=None)
        store.add_message("in", "assistant", "₹500", model="rules", flags={"lang_mismatch": False})
        store.add_message("out", "user", "private")
        store.add_message("in_deleted", "user", "bye")

        it = store.export_eval_opt_in()
        first = next(it)
        store.delete_session("in_deleted")  # deleted mid-export: must not be yielded
        exported = [first, *it]
        assert [e["session_id"] for e in exported] == ["in"]
        (e,) = exported
        assert set(e) == {"session_id", "created_at", "notice_version", "messages"}
        assert [(m["role"], m["content"]) for m in e["messages"]] == [
            ("user", "PNR [pnr] ka refund"),
            ("assistant", "₹500"),
        ]
        assert e["messages"][1]["flags"] == {"lang_mismatch": False}
        assert all("private" not in m["content"] for x in exported for m in x["messages"])


def run_together(workers: int, task: Callable[[int], object]) -> list[object]:
    """Run task(i) on `workers` threads released together by a barrier; any exception fails the test."""
    barrier = threading.Barrier(workers)
    results: list[object] = [None] * workers
    errors: list[BaseException] = []

    def go(i: int) -> None:
        try:
            barrier.wait()
            results[i] = task(i)
        except BaseException as e:  # noqa: BLE001 - surfaced by the assertion below
            errors.append(e)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    return results


@pytest.mark.parametrize("shared", [True, False])
def test_concurrent_spend_reservations_never_exceed_the_cap(tmp_path: Path, shared: bool) -> None:
    path, workers, estimate, cap = tmp_path / "t.db", 24, 0.25, 1.0
    base = Store(path)
    stores = [base] * workers if shared else [Store(path) for _ in range(workers)]
    ids = run_together(workers, lambda i: stores[i].try_reserve_spend(estimate, cap))
    granted = [r for r in ids if r is not None]
    assert len(granted) == 4 and len(set(granted)) == 4
    assert base.spend_today() == pytest.approx(cap)
    # Turns that cost less than their estimate give the rest back once settled.
    for r in granted:
        assert isinstance(r, int)
        base.settle_spend(r, 0.1)
    assert base.spend_today() == pytest.approx(0.4)
    assert base.try_reserve_spend(0.6, cap) is not None and base.try_reserve_spend(0.01, cap) is None
    for s in set(stores):
        s.close()


def test_spend_cap_edges_and_deleted_sessions_keep_their_cost(tmp_path: Path) -> None:
    with Store(tmp_path / "t.db") as store:
        assert store.try_reserve_spend(0.0, 0.0) is None  # a zero cap refuses even a free turn
        free = store.try_reserve_spend(0.0, 1.0)
        assert free is not None
        store.settle_spend(free, 0.0)
        assert store.spend_today() == 0
        store.create_session("s", "tok", "n1", False)
        r = store.try_reserve_spend(0.5, 1.0)
        assert r is not None and store.spend_today() == 0.5  # open: counted at the estimate
        store.add_message("s", "assistant", "ok", cost_usd=0.75)
        store.settle_spend(r, 0.75)  # the real cost may exceed the estimate
        assert store.spend_today() == 0.75
        store.delete_session("s")
        assert store.spend_today() == 0.75
        assert store.try_reserve_spend(0.25, 1.0) is not None
        assert store.try_reserve_spend(0.0, 1.0) is None


def test_v2_file_carries_todays_message_costs_into_the_spend_ledger(tmp_path: Path) -> None:
    path = tmp_path / "v2.db"
    old = sqlite3.connect(path)
    old.executescript(SCHEMA + SCHEMA_V2)
    old.execute("CREATE TABLE schema_version (id INTEGER PRIMARY KEY, version INTEGER NOT NULL, applied_at REAL)")
    old.execute("INSERT INTO schema_version VALUES (1, 2, 0)")
    old.execute("INSERT INTO sessions VALUES ('s1', ?, ?, 'n1', 0)", ("x" * 64, time.time()))
    for cost in (0.3, None, 0.0, 0.2):
        old.execute(
            "INSERT INTO messages (session_id, created_at, day, role, content, cost_usd) "
            "VALUES ('s1', ?, ?, 'assistant', 'ok', ?)",
            (time.time(), today(), cost),
        )
    old.commit()
    old.close()
    with Store(path) as store:
        assert store.schema_version() == 3
        assert store.spend_today() == pytest.approx(0.5)
        assert store.try_reserve_spend(0.6, 1.0) is None


def test_check_token_compares_in_constant_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, str]] = []
    real = store_module.hmac.compare_digest

    def spy(a: str, b: str) -> bool:
        seen.append((a, b))
        return real(a, b)

    monkeypatch.setattr(store_module.hmac, "compare_digest", spy)
    with Store(tmp_path / "t.db") as store:
        store.create_session("s", "tok", "n1", False)
        assert store.check_token("s", "tok") and not store.check_token("s", "nope")
        assert not store.check_token("missing", "tok")
        assert len(seen) == 3  # an unknown session is compared too
        assert store.notice_version("s") == "n1" and store.notice_version("missing") is None


def test_a_blocked_checkpoint_is_retried_then_logged_without_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(store_module, "CHECKPOINT_BUSY_MS", 1)
    monkeypatch.setattr(store_module, "CHECKPOINT_PAUSE_S", 0.0)
    path = tmp_path / "t.db"
    calls: list[tuple[int, int, int]] = []
    with Store(path) as store:
        real = store._checkpoint_once

        def counted() -> tuple[int, int, int]:
            calls.append(real())
            return calls[-1]

        monkeypatch.setattr(store, "_checkpoint_once", counted)
        store.create_session("s", "tok", "n1", False)
        store.add_message("s", "user", "Wombatpur se")
        reader = sqlite3.connect(path)
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM messages").fetchone()  # holds a snapshot: the WAL cannot be reset
        caplog.set_level(logging.WARNING, logger=store_module.__name__)
        store.delete_session("s")
        assert len(calls) == store_module.CHECKPOINT_ATTEMPTS and all(c[0] for c in calls)
        assert "WAL checkpoint after delete_session incomplete" in caplog.text
        assert "Wombatpur" not in caplog.text and "'s'" not in caplog.text
        reader.rollback()
        reader.close()
        calls.clear()
        caplog.clear()
        store.delete_session("s")  # the next checkpoint finishes the job
        assert len(calls) == 1 and calls[0][0] == 0 and not caplog.text
    wal = path.with_name(path.name + "-wal")
    assert not wal.exists() or b"Wombatpur" not in wal.read_bytes()
