"""The Alembic environment of an agent. Its `migrations/env.py` only calls `run_migrations`."""

from __future__ import annotations

from logging.config import fileConfig

import sqlalchemy
from alembic import context
from sqlalchemy import MetaData, pool, text

from agents_common.db import driver_url
from workflows_shared.settings import get_settings


def run_migrations(metadata: MetaData) -> None:
    """Migrate the schema of `metadata`, and touch nothing else: the database may be shared."""
    schema = metadata.schema
    if not schema:
        raise ValueError("an agent's tables need a schema of their own")
    if context.config.config_file_name is not None:
        fileConfig(context.config.config_file_name)

    def include_name(name: str | None, type_: str, parent_names: object) -> bool:
        """Compare only this agent's schema."""
        return type_ != "schema" or name == schema

    options = {
        "target_metadata": metadata,
        "version_table_schema": schema,
        "include_schemas": True,
        "include_name": include_name,
        "include_object": _include_object,
    }
    if context.is_offline_mode():
        context.configure(
            url=_database_url(),
            literal_binds=True,
            dialect_opts={"paramstyle": "named"},
            **options,
        )
        with context.begin_transaction():
            context.run_migrations()
        return
    section = context.config.get_section(context.config.config_ini_section, {})
    section["sqlalchemy.url"] = _database_url()
    connectable = sqlalchemy.engine_from_config(
        section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
        # By default a role named like the schema gets that schema as its default one, which
        # Alembic then reports without a name, so `include_name` would skip it.
        connect_args={"options": "-csearch_path=public"},
    )
    with connectable.connect() as connection:
        connection.execute(text(f"CREATE SCHEMA IF NOT EXISTS {schema}"))
        connection.commit()
        context.configure(connection=connection, **options)
        with context.begin_transaction():
            context.run_migrations()


def _include_object(
    item: object, name: str | None, type_: str, reflected: bool, compare_to: object
) -> bool:
    """Ignore tables that Alembic does not own, such as the checkpointer's."""
    return not (type_ == "table" and reflected and compare_to is None)


def _database_url() -> str:
    """Prefer a URL set by the caller (as tests do), then DATABASE_URL from the env or `.env`."""
    url = context.config.get_main_option("sqlalchemy.url") or get_settings().database_url
    if not url:
        raise RuntimeError("DATABASE_URL is required to run migrations")
    return driver_url(url)
