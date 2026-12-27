"""Where LangGraph keeps the progress of a run: SQLite locally, Postgres when deployed."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psycopg
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy.engine import make_url

from agents_common.settings import CheckpointBackend


@contextmanager
def open_checkpointer(
    backend: CheckpointBackend, *, sqlite_path: Path, database_url: str | None, schema: str
) -> Iterator[BaseCheckpointSaver[Any]]:
    """Open the chosen backend. Postgres tables go in the agent's own `schema`."""
    if backend == "sqlite":
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with SqliteSaver.from_conn_string(str(sqlite_path)) as saver:
            yield saver
        return
    if not database_url:
        raise RuntimeError("DATABASE_URL is required for the Postgres checkpointer")
    with postgres_checkpointer(database_url, schema) as saver:
        yield saver


@contextmanager
def postgres_checkpointer(database_url: str, schema: str) -> Iterator[BaseCheckpointSaver[Any]]:
    url = make_url(database_url).set(drivername="postgresql")
    with ConnectionPool(
        url.render_as_string(hide_password=False),
        min_size=1,
        max_size=8,
        connection_class=psycopg.Connection[dict[str, Any]],
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
            "options": f"-csearch_path={schema}",
        },
    ) as pool:
        with pool.connection() as connection:
            create = sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema))
            connection.execute(create)
        saver = PostgresSaver(pool)
        saver.setup()
        yield saver
