# shared/ — `workflows_shared`

Common code used by two or more projects: settings, logging, data access, model/LLM clients.
Only move code here once at least two projects need it.

## Modules

- `workflows_shared.settings`: `Settings` (pydantic-settings). Secrets come from `.env` and
  everything else from `config.yaml`; an environment variable overrides both. Subclass it for a
  project's own settings, and mark each one that is not a secret with `ConfigKey("section.name")`.
- `workflows_shared.logging`: `get_logger(name)` with a consistent log format.

## Using it from a project

In the project's `pyproject.toml`:

```toml
[project]
dependencies = ["workflows_shared"]

[tool.uv.sources]
workflows_shared = { workspace = true }
```

## Adding a module

Add it under `src/workflows_shared/`, with tests in `tests/`.

## Testing

```bash
make test            # from the repo root
uv run pytest shared # just this package
```
