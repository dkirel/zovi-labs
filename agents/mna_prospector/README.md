# M&A Prospector

An independent, evidence-driven acquisition research prototype. It is designed to find overlooked businesses that fit a configurable investment focus and prepare concise briefs for human review. It does not contact companies or people, and it is not affiliated with or endorsed by any investment firm.

## Status

M0 is the current implementation milestone: workspace and CI wiring, validated campaign configuration, deterministic scoring, a model-client protocol with a fake implementation, and an isolated application-schema migration. Discovery, live model calls, investigation, and review UI are not implemented yet. Work proceeds one milestone at a time; M1 requires written review approval before M2.

## Setup

From the repository root, run `make setup`. Copy `.env.example` to `.env` and set `DATABASE_URL` for local database work. Start local Postgres with `docker compose -f deploy/docker-compose.yml up -d postgres`, then apply the application migration with `make prospector-migrate`.

Config is loaded from this folder by default. Set `PROSPECTOR_CONFIG_DIR` to use another config directory. The `data/` directory is ignored by git and reserved for local checkpoints and outputs.

## Test and lint

From the repository root:

- `uv run pytest agents/mna_prospector`
- `make lint`
- `make test`

Tests use synthetic config and a fake model client; they do not call the network or paid APIs. Database smoke tests use `TEST_DATABASE_URL` and skip locally when it is unset. CI supplies Postgres and treats skipped database tests as failures.
