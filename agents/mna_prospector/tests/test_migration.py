"""Postgres smoke test for isolated migration upgrade and downgrade."""

import os
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

pytestmark = pytest.mark.postgres


@pytest.fixture
def alembic_config() -> Config:
    """Build Alembic config pointing at the test database."""
    database_url = os.environ.get("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is not set")
    parsed = make_url(database_url)
    if parsed.drivername == "postgresql":
        parsed = parsed.set(drivername="postgresql+psycopg")
    config_path = Path(__file__).parents[1] / "alembic.ini"
    config = Config(str(config_path))
    rendered_url = parsed.render_as_string(hide_password=False).replace("%", "%%")
    config.set_main_option("sqlalchemy.url", rendered_url)
    return config


def test_initial_migration_upgrades_and_downgrades(alembic_config: Config) -> None:
    command.downgrade(alembic_config, "base")
    command.upgrade(alembic_config, "head")
    database_url = make_url(os.environ["TEST_DATABASE_URL"])
    if database_url.drivername == "postgresql":
        database_url = database_url.set(drivername="postgresql+psycopg")
    engine = create_engine(database_url)
    try:
        with engine.connect() as connection:
            assert (
                connection.execute(
                    text("SELECT to_regclass('prospector.migration_smoke')")
                ).scalar_one()
                == "prospector.migration_smoke"
            )
            assert (
                connection.execute(
                    text("SELECT to_regclass('prospector.alembic_version')")
                ).scalar_one()
                == "prospector.alembic_version"
            )
            assert (
                connection.execute(
                    text("SELECT to_regclass('public.alembic_version')")
                ).scalar_one()
                is None
            )
        command.downgrade(alembic_config, "base")
        with engine.connect() as connection:
            assert (
                connection.execute(
                    text("SELECT to_regclass('prospector.migration_smoke')")
                ).scalar_one()
                is None
            )
    finally:
        engine.dispose()
