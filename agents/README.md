# agents/

Agentic workflows built with **LangGraph**, one folder per agent.

## Folder convention (`agents/<name>/`)

| Path        | Purpose                                   |
|-------------|-------------------------------------------|
| `graph.py`  | Builds and compiles the graph             |
| `state.py`  | Defines the graph state                   |
| `nodes.py`  | Node functions                            |
| `tools.py`  | Tools the agent can call                  |
| `prompts/`  | Prompt files                              |
| `tests/`    | Tests, with every LLM call mocked         |

Use a checkpointer: SQLite locally, Postgres in deployed environments.
Tests must run without network access or API keys.

## Configuration

All agents share one `conf/` folder, laid out like Kedro's:

| Path                          | Purpose                                                      |
|-------------------------------|--------------------------------------------------------------|
| `conf/base/settings.yaml`     | Settings shared by every agent                               |
| `conf/base/<name>/`           | One agent's `settings.yaml`, and any other config it has     |
| `conf/local/`                 | Your own values, git-ignored. They win over `base/`          |

- Use the same paths and layout in `local/` as in `base/`, with only the values you change. For
  example, `conf/local/mna_prospector/settings.yaml`:

  ```yaml
  prospector:
    models:
      profile: gemini
  ```

- A file in `local/` has to match one in `base/`, so a mistyped name is an error. New files are only
  allowed in subfolders that `base/<name>/` also has, such as `campaigns/`.
- An environment variable overrides both. Its name is next to the setting in the agent's `settings.py`
  or in `shared/src/workflows_shared/settings.py`.
- Secrets go in the root `.env`, never here.
- Every agent's `settings*.yaml` files are read together, so give each agent its own top-level key.
- Run commands from the repo root. Relative paths start there.

## Adding an agent

1. Create `agents/<name>/` with its own `pyproject.toml` (Python 3.11+, src layout or flat,
   depending on `langgraph` and, if needed, `workflows_shared` via
   `[tool.uv.sources] workflows_shared = { workspace = true }`).
2. Register it in the root `pyproject.toml` under `[tool.uv.workspace].members`
   (e.g. `"agents/<name>"`), then run `make setup`.
3. Add a README (what it does, how to run it, how to test it) and a CI path filter
   in `.github/workflows/ci.yml`.
4. Put its config in `conf/base/<name>/`, and its settings in a subclass of
   `workflows_shared.settings.Settings`.

## Current agents

- [M&A Prospector](mna_prospector/README.md): evidence-driven acquisition research, built in milestones.
