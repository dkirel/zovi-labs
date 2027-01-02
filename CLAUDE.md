# CLAUDE.md

## What this repo is
A monorepo for machine learning pipelines (Kedro), agentic workflows (LangGraph),
applications that expose them, shared code, and deployment tooling.
It is standalone: do not import from or reference any other repository.

## Layout
- `pipelines/`  One Kedro project (package `ml_pipelines`) holding every ML pipeline family
- `agents/`     LangGraph workflows, one folder per agent, and `common/` (package `agents_common`) for what they share
- `apps/`       User-facing apps (FastAPI services first, UIs later)
- `shared/`     Common package `workflows_shared`: settings, logging, data access, model/LLM clients
- `deploy/`     docker-compose, CI/CD, infra (Terraform/K8s later)
- `docs/`       Design notes and decisions

## Rules
- Each project is its own installable package with its own `pyproject.toml` and dependencies.
  `pipelines/` is a single project: all pipeline families share its dependencies.
- Projects may import from `shared/` only. Never import one project from another. The one exception:
  agents also import from `agents/common/`, which itself never imports an agent.
- Only move code into `shared/` once two or more projects need it. Code that any agent would need
  goes in `agents/common/` from the start; code about one agent's subject stays with that agent.
- Each project keeps its own Dockerfile next to its code, built from the repo root
  so `shared/` is included. `deploy/` only orchestrates.
- Never commit secrets or data. Use `.env` (git-ignored) and keep `.env.example` up to date.
  gitleaks checks every commit and CI run. When you add a provider, check that `.gitleaks.toml` or
  the gitleaks defaults recognise its keys.
- `.env` holds secrets only. Agent settings go in `agents/conf/`, laid out like Kedro's `conf/`:
  committed values in `base/` (shared ones at the top, each agent's in `base/<name>/`), personal ones in
  the git-ignored `local/`. Mark each with a `ConfigKey` in the agent's settings class.
- Every project has a README covering what it does, how to run it, and how to test it.

## Tooling
- Python 3.11+, managed with uv as a workspace (its members are in the root `pyproject.toml`).
- Kedro is required for all ML pipelines in `pipelines/`. Do not build pipelines with plain scripts or other orchestrators.
- LangGraph is required for all agentic workflows in `agents/`.
- ruff for lint and format, pyright for types, pytest for tests, pre-commit hooks.
- Docker for containers; Docker Compose in `deploy/` for local multi-service runs.
- GitHub Actions for CI: lint and test on every PR, path-filtered per project.
- MLflow (via kedro-mlflow) for experiment tracking; Langfuse for agent tracing.
- Common commands live in the root Makefile: `make setup`, `make lint`, `make fmt`, `make test`.

## Agent folder convention (agents/<name>/)
- `graph.py` builds the graph; `state.py` defines state; `nodes.py` holds node functions;
  `tools.py` holds tools; `prompts/` holds prompt files; `tests/` mocks all LLM calls.
- Model calls, Langfuse tracing, checkpointers, database sessions, prompt and config loading, and page
  fetching come from `agents_common`. Do not write them again in an agent; see `agents/common/README.md`.
- Use a checkpointer (SQLite locally, Postgres in deployed environments).
- Tests must run without network or API keys.
- Config goes in `agents/conf/base/<name>/`, not in the agent's own folder.

## Langfuse skill
`.claude/skills/langfuse/` is a copy of Langfuse's own skill (see `.claude/skills/README.md`). Use it for
Langfuse docs and for reading traces. Where it disagrees with this repo, this repo wins:
- Trace with `TracedProvider` from `agents_common`, not a framework integration or LangChain callback (`docs/decisions/0009-prospector-live-test-tracing.md`).
- Prospector's live tests and paid commands are traced, page text included. `prospector.tracing.enabled` turns
  this off for the commands (`docs/decisions/0013-prospector-traces-real-runs.md`). Do not trace anything else, or
  run live tests or paid commands to check a trace, unless asked: traces hold whole prompts, and both cost money.
- Prompts stay in each agent's `prompts/`. Do not move them to Langfuse prompt management.
- The server is `langfuse_base_url` in `agents/conf/base/settings.yaml` (US), not the EU one in the skill's examples.
  Never put `LANGFUSE_BASE_URL` or `LANGFUSE_HOST` in `.env`, as the skill suggests: settings refuse the first, and `.env` is for secrets.
- Run the CLI from the repo root as `npx @langfuse/cli@1.6.0 --env .env --host https://us.cloud.langfuse.com api <resource> <action>`.
  Keep the version: without it, npx can run a release nobody has looked at, with our keys.
- Read Langfuse docs with WebFetch. `.claude/settings.json` makes `curl` to langfuse.com ask first.
- Change the Langfuse SDK version only when the task is about that.

## Pipeline convention (pipelines/)
- `pipelines/` is one Kedro project. Each pipeline family (e.g. `forecasting`) is a subpackage
  `src/ml_pipelines/<family>/` with its Kedro pipelines in `src/ml_pipelines/<family>/pipelines/<stage>/`
  (`nodes.py`, `pipeline.py`), its config in `conf/base/<family>/` (`catalog.yml`, `parameters*.yml`),
  its tests in `tests/<family>/` and a README next to its code.
- Register a family in `src/ml_pipelines/pipeline_registry.py` (`FAMILIES`); it runs with
  `kedro run -p <family>`, one stage with `kedro run -p <family>.<stage>`.
- Families never import each other; code needed by two families goes in `src/ml_pipelines/common/`
  (or `shared/` if non-pipeline projects need it too).
- Parameter keys and catalog entries share one namespace across families: give a new family's
  parameters a top-level key named after it and prefix its catalog entries and data paths.
  `forecasting` predates this rule and still uses unprefixed names; namespace it before (or when)
  a second family is added.
- Today every Kedro command in the project (any family, `kedro registry list`, `kedro catalog`)
  needs a valid forecasting config: Kedro resolves the whole catalog on every run, and
  forecasting's `${run:...}` paths and `RunContextHook` (registered in `settings.py`) build the
  forecasting `RunConfig` for every session. Before adding a second family, remove this coupling
  (see "Before a second family" in `pipelines/README.md`).
- Local data in git-ignored `pipelines/data/`.
- Nodes are pure functions with unit tests. Parameters go in `conf/base/<family>/parameters*.yml`, never hard-coded.

## Workflow
- Branches: `develop` is the main development branch (and the default branch);
  `master` is production. There is no `main` branch; never create one.
- Create small feature branches off `develop` and open pull requests into `develop`.
  Never commit or push directly to `master`.
- `master` is only updated by merging `develop` for a production release, and only when asked.
- Before finishing any task: run `make lint` and `make test` and fix failures.
- Runtime baselines for pipelines live in `docs/benchmarks/` (e.g. `forecasting-runtimes.md`).
  Check them before judging whether a run is slow, and add a row after every full run you do.
- When adding a project, add it to CI path filters, and register it in the root uv workspace
  (`agents/*` already covers agents).
- After opening a pull request, always watch it (subscribe to its activity) and fix CI
  failures and review feedback until it is green and ready to merge. Do this without being asked.
