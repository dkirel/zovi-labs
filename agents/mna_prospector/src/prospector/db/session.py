"""Engine and session construction."""

from __future__ import annotations

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

SessionFactory = sessionmaker[Session]


def driver_url(url: str) -> str:
    """Select the psycopg 3 driver for a plain `postgresql://` URL."""
    parsed = make_url(url)
    if parsed.drivername in ("postgresql", "postgres"):
        parsed = parsed.set(drivername="postgresql+psycopg")
    return parsed.render_as_string(hide_password=False)


def make_engine(url: str) -> Engine:
    """Create the application engine. SQLite is accepted only so tests can run without a server."""
    if not url.startswith("sqlite"):
        return create_engine(driver_url(url), pool_pre_ping=True)
    engine = create_engine(url, execution_options={"schema_translate_map": {"prospector": None}})
    event.listen(engine, "connect", lambda conn, _: conn.execute("PRAGMA foreign_keys=ON"))
    return engine


def make_session_factory(engine: Engine) -> SessionFactory:
    return sessionmaker(engine, expire_on_commit=False)


def open_sessions(database_url: str | None) -> SessionFactory:
    if not database_url:
        raise ValueError("DATABASE_URL is not set; copy .env.example to .env and set it")
    return make_session_factory(make_engine(database_url))
