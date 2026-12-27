# 0008: Agent config in agents/conf, secrets in .env

## Context

`.env` held API keys and ordinary settings in one flat list. The settings had no grouping, and because `.env` is not committed, a change to one could not be reviewed. Pipelines already keep their config in Kedro's `conf/base/` and `conf/local/`.

## Decision

- `.env` holds secrets only. That includes URLs that can contain a password: `DATABASE_URL` and `PROSPECTOR_FETCH_PROXY`.
- All agent config is in `agents/conf/`, laid out like `pipelines/conf/`. `base/` is committed, with shared settings at the top and a folder for each agent. `local/` is git-ignored and wins over `base/`. It holds contact details and one person's choices, such as a model profile for testing.
- Prospector's `config/` folder moved to `agents/conf/base/mna_prospector/`, next to its `settings.yaml`. Earlier decision records use the old path.
- `local/` changes only the values it gives, also in nested sections. Kedro by default replaces a whole top-level key.
- We copy Kedro's layout, not its config loader. Agents do not otherwise need Kedro.
- An environment variable overrides all of these files, under the same names as before.
- Each setting stays a field of a settings class. `ConfigKey` gives its place in the `settings*.yaml` files, which are read together.
- A setting left in `.env` is an error that names its new place. Otherwise it would silently win over the files, or be ignored.
- A typo in the settings is an error, so it does not fall back to a default. `base/` must have every section that the settings class knows, those sections take only known keys, and `local/` takes only sections that `base/` has. File and folder names in `local/` have to match `base/` too, apart from new files in collections such as `campaigns/`.

## Consequences

- An existing `.env` has to be cleaned up once. The error lists what to move.
- Campaigns about confidential targets can stay in `local/`, out of git.
- An extra, misspelled section in `base/` next to the right one is not noticed, because an agent does not know the sections of the others.
- An agent's config is no longer inside its package folder, so its Docker image has to copy `agents/conf/` too.
