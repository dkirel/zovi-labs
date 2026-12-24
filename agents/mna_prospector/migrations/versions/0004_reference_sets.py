"""Store reference data that is derived from public sources."""

import sqlalchemy as sa
from alembic import op

revision = "0004_reference_sets"
down_revision = "0003_document_is_post"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "reference_sets",
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("key", sa.Text(), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("content", sa.JSON(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_reference_sets")),
        sa.UniqueConstraint("kind", "key", name=op.f("uq_reference_sets_kind_key")),
        schema="prospector",
    )


def downgrade() -> None:
    op.drop_table("reference_sets", schema="prospector")
