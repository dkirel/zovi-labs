# 0008: Settings in config.yaml, secrets in .env

## Context

`.env` held API keys and ordinary settings in one flat list. The settings had no grouping, and because `.env` is not committed, a change to one could not be reviewed.

## Decision

- `.env` holds secrets only. That includes URLs that can contain a password: `DATABASE_URL` and `PROSPECTOR_FETCH_PROXY`.
- Every other setting is in the committed root `config.yaml`, grouped by project and then by topic.
- An environment variable overrides both files, under the same names as before. Earlier decision records use those names.
- Each setting stays a field of a settings class. `ConfigKey` gives its place in `config.yaml`.
- A setting left in `.env` is an error that names its new place. Otherwise it would silently win over `config.yaml`, or be ignored.
- An unknown key in a section that the settings class knows is an error, so a typo does not fall back to a default.

## Consequences

- An existing `.env` has to be cleaned up once. The error lists what to move.
- To change a setting without committing it, set its environment variable.
- `agents/mna_prospector/config/` is unchanged. It describes what to research and how to judge it, while the root file says how to run.
- Kedro pipelines keep their parameters in `pipelines/conf/`.
