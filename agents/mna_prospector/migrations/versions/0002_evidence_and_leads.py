"""Tables for discovery, evidence, scoring, briefs and model calls.

Revision ID: 0002_evidence_and_leads
Revises: 0001_m0_smoke
Create Date: 2026-12-23 12:52:22.426476
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_evidence_and_leads"
down_revision: str | None = "0001_m0_smoke"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "brands",
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("primary_domain", sa.Text(), nullable=True),
        sa.Column("website", sa.Text(), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_brands")),
        sa.UniqueConstraint("primary_domain", name=op.f("uq_brands_primary_domain")),
        schema="prospector",
    )
    op.create_table(
        "campaigns",
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("focus", sa.Text(), nullable=False),
        sa.Column("geography", sa.Text(), nullable=False),
        sa.Column("config_hash", sa.Text(), nullable=False),
        sa.Column("resolved_config", sa.JSON(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_campaigns")),
        sa.UniqueConstraint("name", name=op.f("uq_campaigns_name")),
        schema="prospector",
    )
    op.create_table(
        "documents",
        sa.Column("url", sa.Text(), nullable=False),
        sa.Column("final_url", sa.Text(), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("published_on", sa.Date(), nullable=True),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("content_hash", sa.Text(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("links", sa.JSON(), nullable=False),
        sa.Column("asset_hosts", sa.JSON(), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_documents")),
        schema="prospector",
    )
    op.create_index(
        op.f("ix_documents_url"), "documents", ["url"], unique=False, schema="prospector"
    )
    op.create_table(
        "places",
        sa.Column("overture_id", sa.Text(), nullable=False),
        sa.Column("release", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("address", sa.Text(), nullable=True),
        sa.Column("locality", sa.Text(), nullable=True),
        sa.Column("region", sa.Text(), nullable=True),
        sa.Column("postcode", sa.Text(), nullable=True),
        sa.Column("lat", sa.Float(), nullable=False),
        sa.Column("lon", sa.Float(), nullable=False),
        sa.Column("taxonomy_primary", sa.Text(), nullable=True),
        sa.Column("taxonomy_hierarchy", sa.JSON(), nullable=False),
        sa.Column("basic_category", sa.Text(), nullable=True),
        sa.Column("operating_status", sa.Text(), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("website", sa.Text(), nullable=True),
        sa.Column("socials", sa.JSON(), nullable=False),
        sa.Column("phones", sa.JSON(), nullable=False),
        sa.Column("source_attribution", sa.JSON(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_places")),
        sa.UniqueConstraint("overture_id", name=op.f("uq_places_overture_id")),
        schema="prospector",
    )
    op.create_table(
        "brand_places",
        sa.Column("brand_id", sa.Uuid(), nullable=False),
        sa.Column("place_id", sa.Uuid(), nullable=False),
        sa.Column("match_method", sa.String(length=32), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["brand_id"], ["prospector.brands.id"], name=op.f("fk_brand_places_brand_id")
        ),
        sa.ForeignKeyConstraint(
            ["place_id"], ["prospector.places.id"], name=op.f("fk_brand_places_place_id")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_brand_places")),
        sa.UniqueConstraint("place_id", name=op.f("uq_brand_places_place_id")),
        schema="prospector",
    )
    op.create_index(
        op.f("ix_brand_places_brand_id"),
        "brand_places",
        ["brand_id"],
        unique=False,
        schema="prospector",
    )
    op.create_index(
        op.f("ix_brand_places_place_id"),
        "brand_places",
        ["place_id"],
        unique=False,
        schema="prospector",
    )
    op.create_table(
        "candidates",
        sa.Column("campaign_id", sa.Uuid(), nullable=False),
        sa.Column("brand_id", sa.Uuid(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("status_reason", sa.Text(), nullable=True),
        sa.Column("discovery_channels", sa.JSON(), nullable=False),
        sa.Column("anchors", sa.JSON(), nullable=False),
        sa.Column("interest", sa.String(length=16), nullable=True),
        sa.Column("screen_quote", sa.Text(), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["brand_id"], ["prospector.brands.id"], name=op.f("fk_candidates_brand_id")
        ),
        sa.ForeignKeyConstraint(
            ["campaign_id"], ["prospector.campaigns.id"], name=op.f("fk_candidates_campaign_id")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_candidates")),
        sa.UniqueConstraint(
            "campaign_id", "brand_id", name=op.f("uq_candidates_campaign_id_brand_id")
        ),
        schema="prospector",
    )
    op.create_index(
        op.f("ix_candidates_brand_id"),
        "candidates",
        ["brand_id"],
        unique=False,
        schema="prospector",
    )
    op.create_index(
        op.f("ix_candidates_campaign_id"),
        "candidates",
        ["campaign_id"],
        unique=False,
        schema="prospector",
    )
    op.create_index(
        op.f("ix_candidates_status"), "candidates", ["status"], unique=False, schema="prospector"
    )
    op.create_table(
        "leads",
        sa.Column("campaign_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("url", sa.Text(), nullable=True),
        sa.Column("place_name", sa.Text(), nullable=True),
        sa.Column("query", sa.Text(), nullable=False),
        sa.Column("anchor", sa.Text(), nullable=False),
        sa.Column("quote", sa.Text(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("brand_id", sa.Uuid(), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["brand_id"], ["prospector.brands.id"], name=op.f("fk_leads_brand_id")
        ),
        sa.ForeignKeyConstraint(
            ["campaign_id"], ["prospector.campaigns.id"], name=op.f("fk_leads_campaign_id")
        ),
        sa.ForeignKeyConstraint(
            ["document_id"], ["prospector.documents.id"], name=op.f("fk_leads_document_id")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_leads")),
        sa.UniqueConstraint(
            "campaign_id", "name", "document_id", name=op.f("uq_leads_campaign_id_name_document_id")
        ),
        schema="prospector",
    )
    op.create_index(
        op.f("ix_leads_brand_id"), "leads", ["brand_id"], unique=False, schema="prospector"
    )
    op.create_index(
        op.f("ix_leads_campaign_id"), "leads", ["campaign_id"], unique=False, schema="prospector"
    )
    op.create_index(
        op.f("ix_leads_document_id"), "leads", ["document_id"], unique=False, schema="prospector"
    )
    op.create_table(
        "runs",
        sa.Column("candidate_id", sa.Uuid(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("force_brief", sa.Boolean(), nullable=False),
        sa.Column("prompt_versions", sa.JSON(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("stop_reason", sa.Text(), nullable=True),
        sa.Column("cost_usd", sa.Float(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["candidate_id"], ["prospector.candidates.id"], name=op.f("fk_runs_candidate_id")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_runs")),
        schema="prospector",
    )
    op.create_index(
        op.f("ix_runs_candidate_id"), "runs", ["candidate_id"], unique=False, schema="prospector"
    )
    op.create_table(
        "briefs",
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("content_json", sa.JSON(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["prospector.runs.id"], name=op.f("fk_briefs_run_id")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_briefs")),
        sa.UniqueConstraint("run_id", name=op.f("uq_briefs_run_id")),
        schema="prospector",
    )
    op.create_index(
        op.f("ix_briefs_run_id"), "briefs", ["run_id"], unique=False, schema="prospector"
    )
    op.create_table(
        "claims",
        sa.Column("brand_id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("parent_id", sa.Uuid(), nullable=True),
        sa.Column("question_id", sa.Text(), nullable=False),
        sa.Column("topic", sa.Text(), nullable=False),
        sa.Column("claim_type", sa.String(length=32), nullable=False),
        sa.Column("statement", sa.Text(), nullable=False),
        sa.Column("value_json", sa.JSON(), nullable=True),
        sa.Column("quote", sa.Text(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("source_class", sa.String(length=32), nullable=False),
        sa.Column("ownership_signal", sa.String(length=32), nullable=False),
        sa.Column("temporal_kind", sa.String(length=16), nullable=False),
        sa.Column("as_of", sa.Date(), nullable=True),
        sa.Column("support", sa.String(length=16), nullable=False),
        sa.Column("support_note", sa.Text(), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["brand_id"], ["prospector.brands.id"], name=op.f("fk_claims_brand_id")
        ),
        sa.ForeignKeyConstraint(
            ["document_id"], ["prospector.documents.id"], name=op.f("fk_claims_document_id")
        ),
        sa.ForeignKeyConstraint(
            ["parent_id"], ["prospector.claims.id"], name=op.f("fk_claims_parent_id")
        ),
        sa.ForeignKeyConstraint(["run_id"], ["prospector.runs.id"], name=op.f("fk_claims_run_id")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_claims")),
        schema="prospector",
    )
    op.create_index(
        op.f("ix_claims_brand_id"), "claims", ["brand_id"], unique=False, schema="prospector"
    )
    op.create_index(
        op.f("ix_claims_document_id"), "claims", ["document_id"], unique=False, schema="prospector"
    )
    op.create_index(
        op.f("ix_claims_parent_id"), "claims", ["parent_id"], unique=False, schema="prospector"
    )
    op.create_index(
        op.f("ix_claims_run_id"), "claims", ["run_id"], unique=False, schema="prospector"
    )
    op.create_table(
        "dimension_grades",
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("dimension", sa.Text(), nullable=False),
        sa.Column("grade", sa.Integer(), nullable=True),
        sa.Column("strength", sa.String(length=16), nullable=True),
        sa.Column("claim_ids", sa.JSON(), nullable=False),
        sa.Column("adjustments", sa.JSON(), nullable=False),
        sa.Column("rationale", sa.Text(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id"], ["prospector.runs.id"], name=op.f("fk_dimension_grades_run_id")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_dimension_grades")),
        sa.UniqueConstraint(
            "run_id", "dimension", name=op.f("uq_dimension_grades_run_id_dimension")
        ),
        schema="prospector",
    )
    op.create_index(
        op.f("ix_dimension_grades_run_id"),
        "dimension_grades",
        ["run_id"],
        unique=False,
        schema="prospector",
    )
    op.create_table(
        "gate_results",
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("gate", sa.Text(), nullable=False),
        sa.Column("result", sa.String(length=16), nullable=False),
        sa.Column("basis", sa.Text(), nullable=True),
        sa.Column("claim_ids", sa.JSON(), nullable=False),
        sa.Column("adjustments", sa.JSON(), nullable=False),
        sa.Column("rationale", sa.Text(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id"], ["prospector.runs.id"], name=op.f("fk_gate_results_run_id")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_gate_results")),
        sa.UniqueConstraint("run_id", "gate", name=op.f("uq_gate_results_run_id_gate")),
        schema="prospector",
    )
    op.create_index(
        op.f("ix_gate_results_run_id"),
        "gate_results",
        ["run_id"],
        unique=False,
        schema="prospector",
    )
    op.create_table(
        "model_calls",
        sa.Column("run_id", sa.Uuid(), nullable=True),
        sa.Column("stage", sa.String(length=32), nullable=True),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("prompt_version", sa.Text(), nullable=False),
        sa.Column("request_key", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("response_json", sa.JSON(), nullable=True),
        sa.Column("input_tokens", sa.Integer(), nullable=False),
        sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("cache_read_tokens", sa.Integer(), nullable=False),
        sa.Column("cache_write_tokens", sa.Integer(), nullable=False),
        sa.Column("web_search_requests", sa.Integer(), nullable=False),
        sa.Column("cost_usd", sa.Float(), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id"], ["prospector.runs.id"], name=op.f("fk_model_calls_run_id")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_model_calls")),
        sa.UniqueConstraint("request_key", name=op.f("uq_model_calls_request_key")),
        schema="prospector",
    )
    op.create_index(
        op.f("ix_model_calls_run_id"), "model_calls", ["run_id"], unique=False, schema="prospector"
    )
    op.create_index(
        op.f("ix_model_calls_status"), "model_calls", ["status"], unique=False, schema="prospector"
    )
    op.create_table(
        "scorecards",
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("fit", sa.Float(), nullable=True),
        sa.Column("coverage", sa.Float(), nullable=False),
        sa.Column("fit_floor", sa.Float(), nullable=False),
        sa.Column("fit_ceiling", sa.Float(), nullable=False),
        sa.Column("weak_share", sa.Float(), nullable=True),
        sa.Column("outcome", sa.String(length=32), nullable=False),
        sa.Column("recommended", sa.Boolean(), nullable=False),
        sa.Column("blockers", sa.JSON(), nullable=False),
        sa.Column("config_hash", sa.Text(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id"], ["prospector.runs.id"], name=op.f("fk_scorecards_run_id")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_scorecards")),
        sa.UniqueConstraint("run_id", name=op.f("uq_scorecards_run_id")),
        schema="prospector",
    )
    op.create_index(
        op.f("ix_scorecards_run_id"), "scorecards", ["run_id"], unique=False, schema="prospector"
    )
    op.create_table(
        "claim_conflicts",
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("claim_a_id", sa.Uuid(), nullable=False),
        sa.Column("claim_b_id", sa.Uuid(), nullable=False),
        sa.Column("resolution", sa.String(length=32), nullable=False),
        sa.Column("winning_claim_id", sa.Uuid(), nullable=True),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["claim_a_id"], ["prospector.claims.id"], name=op.f("fk_claim_conflicts_claim_a_id")
        ),
        sa.ForeignKeyConstraint(
            ["claim_b_id"], ["prospector.claims.id"], name=op.f("fk_claim_conflicts_claim_b_id")
        ),
        sa.ForeignKeyConstraint(
            ["run_id"], ["prospector.runs.id"], name=op.f("fk_claim_conflicts_run_id")
        ),
        sa.ForeignKeyConstraint(
            ["winning_claim_id"],
            ["prospector.claims.id"],
            name=op.f("fk_claim_conflicts_winning_claim_id"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_claim_conflicts")),
        sa.UniqueConstraint(
            "run_id",
            "claim_a_id",
            "claim_b_id",
            name=op.f("uq_claim_conflicts_run_id_claim_a_id_claim_b_id"),
        ),
        schema="prospector",
    )
    op.create_index(
        op.f("ix_claim_conflicts_claim_a_id"),
        "claim_conflicts",
        ["claim_a_id"],
        unique=False,
        schema="prospector",
    )
    op.create_index(
        op.f("ix_claim_conflicts_claim_b_id"),
        "claim_conflicts",
        ["claim_b_id"],
        unique=False,
        schema="prospector",
    )
    op.create_index(
        op.f("ix_claim_conflicts_run_id"),
        "claim_conflicts",
        ["run_id"],
        unique=False,
        schema="prospector",
    )
    op.create_index(
        op.f("ix_claim_conflicts_winning_claim_id"),
        "claim_conflicts",
        ["winning_claim_id"],
        unique=False,
        schema="prospector",
    )


def downgrade() -> None:
    op.drop_index(
        op.f("ix_claim_conflicts_winning_claim_id"),
        table_name="claim_conflicts",
        schema="prospector",
    )
    op.drop_index(
        op.f("ix_claim_conflicts_run_id"), table_name="claim_conflicts", schema="prospector"
    )
    op.drop_index(
        op.f("ix_claim_conflicts_claim_b_id"), table_name="claim_conflicts", schema="prospector"
    )
    op.drop_index(
        op.f("ix_claim_conflicts_claim_a_id"), table_name="claim_conflicts", schema="prospector"
    )
    op.drop_table("claim_conflicts", schema="prospector")
    op.drop_index(op.f("ix_scorecards_run_id"), table_name="scorecards", schema="prospector")
    op.drop_table("scorecards", schema="prospector")
    op.drop_index(op.f("ix_model_calls_status"), table_name="model_calls", schema="prospector")
    op.drop_index(op.f("ix_model_calls_run_id"), table_name="model_calls", schema="prospector")
    op.drop_table("model_calls", schema="prospector")
    op.drop_index(op.f("ix_gate_results_run_id"), table_name="gate_results", schema="prospector")
    op.drop_table("gate_results", schema="prospector")
    op.drop_index(
        op.f("ix_dimension_grades_run_id"), table_name="dimension_grades", schema="prospector"
    )
    op.drop_table("dimension_grades", schema="prospector")
    op.drop_index(op.f("ix_claims_run_id"), table_name="claims", schema="prospector")
    op.drop_index(op.f("ix_claims_parent_id"), table_name="claims", schema="prospector")
    op.drop_index(op.f("ix_claims_document_id"), table_name="claims", schema="prospector")
    op.drop_index(op.f("ix_claims_brand_id"), table_name="claims", schema="prospector")
    op.drop_table("claims", schema="prospector")
    op.drop_index(op.f("ix_briefs_run_id"), table_name="briefs", schema="prospector")
    op.drop_table("briefs", schema="prospector")
    op.drop_index(op.f("ix_runs_candidate_id"), table_name="runs", schema="prospector")
    op.drop_table("runs", schema="prospector")
    op.drop_index(op.f("ix_leads_document_id"), table_name="leads", schema="prospector")
    op.drop_index(op.f("ix_leads_campaign_id"), table_name="leads", schema="prospector")
    op.drop_index(op.f("ix_leads_brand_id"), table_name="leads", schema="prospector")
    op.drop_table("leads", schema="prospector")
    op.drop_index(op.f("ix_candidates_status"), table_name="candidates", schema="prospector")
    op.drop_index(op.f("ix_candidates_campaign_id"), table_name="candidates", schema="prospector")
    op.drop_index(op.f("ix_candidates_brand_id"), table_name="candidates", schema="prospector")
    op.drop_table("candidates", schema="prospector")
    op.drop_index(op.f("ix_brand_places_place_id"), table_name="brand_places", schema="prospector")
    op.drop_index(op.f("ix_brand_places_brand_id"), table_name="brand_places", schema="prospector")
    op.drop_table("brand_places", schema="prospector")
    op.drop_table("places", schema="prospector")
    op.drop_index(op.f("ix_documents_url"), table_name="documents", schema="prospector")
    op.drop_table("documents", schema="prospector")
    op.drop_table("campaigns", schema="prospector")
    op.drop_table("brands", schema="prospector")
