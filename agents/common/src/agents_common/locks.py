"""Locks that hold between threads and between processes that share a database."""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from typing import Any

import psycopg
from sqlalchemy import Engine

from agents_common.db import SessionFactory

# Notice a dead connection within a minute, and keep network devices from dropping an idle one.
_KEEPALIVE: dict[str, Any] = {
    "keepalives": 1,
    "keepalives_idle": 30,
    "keepalives_interval": 10,
    "keepalives_count": 3,
}


class LockLostError(RuntimeError):
    """The connection that held a lock is gone, so somebody else may have the lock by now."""


@dataclass(frozen=True)
class Lock:
    obtained: bool
    # Raises `LockLostError` if the lock is no longer held. Call it between the steps of long work.
    check: Callable[[], None] = lambda: None


_local: dict[tuple[str, str], threading.Lock] = {}
_local_guard = threading.Lock()


@contextmanager
def hold_lock(sessions: SessionFactory, name: str, *, wait: bool = True) -> Iterator[Lock]:
    """Hold the lock `name` on this database, and tell whether it was obtained.

    With `wait` it always is, once whoever has it lets go. A process that dies loses its locks, so
    nothing has to be cleaned up afterwards.

    Postgres keeps the lock for as long as its connection is open, so each lock has a connection of
    its own. A pooler between them has to work per session, not per transaction.
    """
    engine: Engine = sessions.kw["bind"]
    if engine.dialect.name == "sqlite":
        # Only tests use SQLite, within one process.
        with _local_guard:
            lock = _local.setdefault((str(engine.url), name), threading.Lock())
        obtained = lock.acquire(blocking=wait)
        try:
            yield Lock(obtained)
        finally:
            if obtained:
                lock.release()
        return
    url = engine.url.set(drivername="postgresql").render_as_string(hide_password=False)
    with closing(psycopg.connect(url, autocommit=True, **_KEEPALIVE)) as connection:

        def check() -> None:
            try:
                connection.execute("SELECT 1")
            except psycopg.OperationalError as error:
                raise LockLostError(f"lost the database connection that held {name!r}") from error

        connection.execute("SET idle_session_timeout = 0")
        if wait:
            connection.execute("SELECT pg_advisory_lock(%s)", [_number(name)])
            yield Lock(True, check)
        else:
            row = connection.execute("SELECT pg_try_advisory_lock(%s)", [_number(name)]).fetchone()
            yield Lock(bool(row and row[0]), check)


def _number(name: str) -> int:
    """Postgres identifies a lock by a signed 64-bit number."""
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big", signed=True)
