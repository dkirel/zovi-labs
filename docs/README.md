# docs/

Design notes and decisions.

## Adding a document

- Design notes: `docs/<topic>.md`.
- Decisions: `docs/decisions/NNNN-short-title.md` (numbered, one decision per file),
  covering context, the decision, and its consequences.

## Decisions

- [0001: Forecast backend protocol and forecast contract](decisions/0001-forecast-backend-and-contract.md)
- [0002: Hierarchy and reconciliation](decisions/0002-hierarchy-and-reconciliation.md)
- [0003: Prospector milestone boundaries and data isolation](decisions/0003-prospector-milestone-boundaries.md)
- [0004: Prospector end-to-end test version](decisions/0004-prospector-end-to-end-test-version.md)
- [0005: Prospector reference data is derived, not committed](decisions/0005-prospector-reference-data.md)
- [0006: Prospector model providers](decisions/0006-prospector-model-providers.md)
- [0007: Prospector search providers](decisions/0007-prospector-search-providers.md)
- [0008: Agent config in agents/conf, secrets in .env](decisions/0008-settings-and-secrets.md)
- [0009: Langfuse traces the Prospector live tests only](decisions/0009-prospector-live-test-tracing.md)
- [0010: What agents share is in agents/common](decisions/0010-agents-common-package.md)
- [0011: One command per run, and costs counted before they are known](decisions/0011-agent-runs-and-call-costs.md)
- [0012: Prospector uses Gemini for real research](decisions/0012-prospector-gemini-for-research.md)
- [0013: Prospector traces real runs by default](decisions/0013-prospector-traces-real-runs.md)
