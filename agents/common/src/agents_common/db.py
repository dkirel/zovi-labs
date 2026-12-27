"""Sessions, and the base for an agent's tables. Each agent keeps its tables in its own schema."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Engine,
    Float,
    Integer,
    MetaData,
    String,
    Text,
    TypeDecorator,
    Uuid,
    create_engine,
    event,
)
from sqlalchemy.engine import Dialect, make_url
from sqlalchemy.orm import Mapped, Session, mapped_column, sessionmaker

from agents_common.utils.clock import utc_now

SessionFactory = sessionmaker[Session]


class UtcDateTime(TypeDecorator[datetime]):
    """A timezone-aware timestamp on every backend; SQLite would otherwise drop the zone."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value


COLUMN_TYPES: dict[Any, Any] = {
    dict[str, Any]: JSON,
    list[Any]: JSON,
    list[str]: JSON,
    str: Text,
    datetime: UtcDateTime,
    date: Date,
    float: Float,
    bool: Boolean,
    int: Integer,
}


def schema_metadata(schema: str) -> MetaData:
    """Metadata for an agent's schema, with constraint names that migrations can rely on."""
    return MetaData(
        schema=schema,
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s",
            "pk": "pk_%(table_name)s",
        },
    )


class Record:
    """Columns of every table. An agent's declarative base combines it with its own schema:

    class Base(Record, DeclarativeBase):
        metadata = schema_metadata("my_agent")
        type_annotation_map = COLUMN_TYPES
    """

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(default=utc_now)


class ModelCallRecord:
    """Columns of the table that `agents_common.llm.call_log` writes to. Mix it into a table.

    Redefine `run_id` there to point it at the agent's own table of runs.
    """

    request_key: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime]
    run_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, index=True)
    stage: Mapped[str | None] = mapped_column(String(32))
    role: Mapped[str] = mapped_column(String(32))
    model: Mapped[str]
    prompt_version: Mapped[str]
    status: Mapped[str] = mapped_column(String(16), index=True)
    error: Mapped[str | None]
    response_json: Mapped[dict[str, Any] | None]
    input_tokens: Mapped[int] = mapped_column(default=0)
    output_tokens: Mapped[int] = mapped_column(default=0)
    cache_read_tokens: Mapped[int] = mapped_column(default=0)
    cache_write_tokens: Mapped[int] = mapped_column(default=0)
    web_search_requests: Mapped[int] = mapped_column(default=0)
    cost_usd: Mapped[float] = mapped_column(default=0.0)
    latency_ms: Mapped[int | None]


def driver_url(url: str) -> str:
    """Select the psycopg 3 driver for a plain `postgresql://` URL."""
    parsed = make_url(url)
    if parsed.drivername in ("postgresql", "postgres"):
        parsed = parsed.set(drivername="postgresql+psycopg")
    return parsed.render_as_string(hide_password=False)


def make_engine(url: str, schema: str) -> Engine:
    """Create the engine. SQLite is accepted only so tests can run without a server."""
    if not url.startswith("sqlite"):
        return create_engine(driver_url(url), pool_pre_ping=True)
    engine = create_engine(url, execution_options={"schema_translate_map": {schema: None}})
    event.listen(engine, "connect", lambda conn, _: conn.execute("PRAGMA foreign_keys=ON"))
    return engine


def make_session_factory(engine: Engine) -> SessionFactory:
    return sessionmaker(engine, expire_on_commit=False)


def open_sessions(database_url: str | None, schema: str) -> SessionFactory:
    if not database_url:
        raise ValueError("DATABASE_URL is not set; copy .env.example to .env and set it")
    return make_session_factory(make_engine(database_url, schema))
