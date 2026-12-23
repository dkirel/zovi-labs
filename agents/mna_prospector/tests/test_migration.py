"""Migration tests: URL selection (offline) and a Postgres upgrade/downgrade smoke test."""

import os
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy
from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, create_engine, text
from sqlalchemy.engine import make_url

from workflows_shared.settings import get_settings

CONFIG_PATH = Path(__file__).parents[1] / "alembic.ini"


class _EngineRequestedError(Exception):
    """Stops a migration run before it connects anywhere."""


@pytest.mark.parametrize(
    ("configured_url", "expected_host"),
    [("postgresql+psycopg://configured.invalid/db", "configured.invalid"), (None, "app.invalid")],
)
def test_migration_url_never_mixes_up_databases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    configured_url: str | None,
    expected_host: str,
) -> None:
    """An explicit URL wins over DATABASE_URL, and TEST_DATABASE_URL is never picked up."""
    app_url = "postgresql://app.invalid/db"
    if configured_url:
        monkeypatch.setenv("DATABASE_URL", app_url)
    else:
        monkeypatch.delenv("DATABASE_URL", raising=False)
        (tmp_path / ".env").write_text(f"DATABASE_URL={app_url}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TEST_DATABASE_URL", "postgresql://test.invalid/db")
    urls: list[str] = []

    def capture(section: dict[str, Any], **_: Any) -> None:
        urls.append(section["sqlalchemy.url"])
        raise _EngineRequestedError

    monkeypatch.setattr(sqlalchemy, "engine_from_config", capture)
    config = Config(str(CONFIG_PATH))
    if configured_url:
        config.set_main_option("sqlalchemy.url", configured_url)

    get_settings.cache_clear()
    try:
        with pytest.raises(_EngineRequestedError):
            command.upgrade(config, "head")
    finally:
        get_settings.cache_clear()

    assert [make_url(url).host for url in urls] == [expected_host]


@pytest.fixture
def alembic_config() -> Config:
    """Build Alembic config pointing at the test database."""
    database_url = os.environ.get("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is not set")
    parsed = make_url(database_url)
    if parsed.drivername == "postgresql":
        parsed = parsed.set(drivername="postgresql+psycopg")
    config = Config(str(CONFIG_PATH))
    rendered_url = parsed.render_as_string(hide_password=False).replace("%", "%%")
    config.set_main_option("sqlalchemy.url", rendered_url)
    return config


def _table_exists(connection: Connection, qualified_name: str) -> bool:
    """Check existence without comparing the regclass text, which depends on search_path."""
    query = text("SELECT to_regclass(:name) IS NOT NULL")
    return bool(connection.execute(query, {"name": qualified_name}).scalar_one())


@pytest.mark.postgres
def test_initial_migration_upgrades_and_downgrades(alembic_config: Config) -> None:
    command.downgrade(alembic_config, "base")
    command.upgrade(alembic_config, "head")
    database_url = make_url(os.environ["TEST_DATABASE_URL"])
    if database_url.drivername == "postgresql":
        database_url = database_url.set(drivername="postgresql+psycopg")
    engine = create_engine(database_url)
    try:
        with engine.connect() as connection:
            assert _table_exists(connection, "prospector.migration_smoke")
            assert _table_exists(connection, "prospector.alembic_version")
            assert not _table_exists(connection, "public.alembic_version")
        command.downgrade(alembic_config, "base")
        with engine.connect() as connection:
            assert not _table_exists(connection, "prospector.migration_smoke")
    finally:
        engine.dispose()
