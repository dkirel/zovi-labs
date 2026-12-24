"""Mark stored documents that are dated posts."""

import sqlalchemy as sa
from alembic import op

revision = "0003_document_is_post"
down_revision = "0002_evidence_and_leads"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("is_post", sa.Boolean(), server_default=sa.false(), nullable=False),
        schema="prospector",
    )


def downgrade() -> None:
    op.drop_column("documents", "is_post", schema="prospector")
