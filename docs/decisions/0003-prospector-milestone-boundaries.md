# 0003: Prospector milestone boundaries and data isolation

## Context

The Prospector specification calls for a staged implementation of an evidence-driven research workflow. Its first milestone must establish a separately installable package, CI and local database wiring, validated campaign configuration, deterministic scoring, a model-client seam, and an isolated application schema. It must not prematurely add discovery, live model calls, or the review application.

## Decision

Implement the Prospector as the `agents/mna_prospector/` uv workspace member with the import package `prospector`. Keep paid model integration behind `prospector.llm`, with an offline fake client in M0. Place application migrations and the Alembic version table in the `prospector` Postgres schema. Require the dedicated CI test job in `ci-ok`, and bind the local Postgres port to loopback.

Build one milestone at a time. M1 is a human quality checkpoint: do not begin M2 until the user approves an M1 brief in writing.

## Consequences

- M0 configuration and scoring can be tested without network access, model credentials, or a live dataset.
- The initial migration smoke test validates schema isolation before domain tables are introduced.
- The `data/` directory remains local-only; fetched pages, labels, briefs, and outputs must never enter source control.
- Provider integration and its model/tool pricing must be verified against current official documentation before M1 paid calls are implemented.
