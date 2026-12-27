"""Alembic environment for the Prospector application schema."""

from agents_common.migrations import run_migrations
from prospector.db.models import Base

run_migrations(Base.metadata)
