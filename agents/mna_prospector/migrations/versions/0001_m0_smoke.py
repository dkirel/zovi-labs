from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001_m0_smoke"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE SCHEMA IF NOT EXISTS prospector")
    op.create_table(
        "migration_smoke",
        sa.Column("id", sa.Integer(), primary_key=True),
        schema="prospector",
    )


def downgrade() -> None:
    op.drop_table("migration_smoke", schema="prospector")
