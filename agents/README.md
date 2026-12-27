# agents/

Agentic workflows built with **LangGraph**, one folder per agent.

| Folder     | Purpose                                                                             |
|------------|-------------------------------------------------------------------------------------|
| `<name>/`  | One agent: its graph, prompts, tables and tests                                     |
| `common/`  | [`agents_common`](common/README.md): model calls, tracing, database, checkpoints    |
| `conf/`    | The config of every agent                                                           |

Agents never import each other. A test in `common/` checks this.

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
- Commands work from any folder in the repo. Relative paths in settings start at its root.

## Adding an agent

1. Create `agents/<name>/` with its own `pyproject.toml` (Python 3.11+, code in `src/<package>/`,
   depending on `langgraph` and `agents_common` via
   `[tool.uv.sources] agents_common = { workspace = true }`).
2. Register it in the root `pyproject.toml` under `[tool.uv.workspace].members`
   (e.g. `"agents/<name>"`), add the package to `known-first-party`, then run `make setup`.
3. Add a README (what it does, how to run it, how to test it) and a CI path filter
   in `.github/workflows/ci.yml` that includes `agents/common/**`.
4. Put its config in `conf/base/<name>/`, and its settings in a subclass of
   `agents_common.settings.AgentSettings`.
5. Set up model calls, the call log and tracing as described in
   [`common/README.md`](common/README.md#model-calls-in-a-new-agent).

## Current agents

- [M&A Prospector](mna_prospector/README.md): evidence-driven acquisition research, built in milestones.
