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

## Adding an agent

1. Create `agents/<name>/` with its own `pyproject.toml` (Python 3.11+, src layout or flat,
   depending on `langgraph` and, if needed, `workflows_shared` via
   `[tool.uv.sources] workflows_shared = { workspace = true }`).
2. Register it in the root `pyproject.toml` under `[tool.uv.workspace].members`
   (e.g. `"agents/<name>"`), then run `make setup`.
3. Add a README (what it does, how to run it, how to test it) and a CI path filter
   in `.github/workflows/ci.yml`.
## Current agents

- [M&A Prospector](mna_prospector/README.md): evidence-driven acquisition research, built in milestones.
