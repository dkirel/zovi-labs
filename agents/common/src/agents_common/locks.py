"""Locks that hold between threads and between processes that share a database."""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager

import psycopg
from sqlalchemy import Engine

from agents_common.db import SessionFactory

_local: dict[tuple[str, str], threading.Lock] = {}
_local_guard = threading.Lock()


@contextmanager
def hold_lock(sessions: SessionFactory, name: str, *, wait: bool = True) -> Iterator[bool]:
    """Hold the lock `name` on this database. Yields whether it was obtained.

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
            yield obtained
        finally:
            if obtained:
                lock.release()
        return
    url = engine.url.set(drivername="postgresql").render_as_string(hide_password=False)
    with closing(psycopg.connect(url, autocommit=True)) as connection:
        if wait:
            connection.execute("SELECT pg_advisory_lock(%s)", [_number(name)])
            yield True
        else:
            row = connection.execute("SELECT pg_try_advisory_lock(%s)", [_number(name)]).fetchone()
            yield bool(row and row[0])


def _number(name: str) -> int:
    """Postgres identifies a lock by a signed 64-bit number."""
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big", signed=True)
