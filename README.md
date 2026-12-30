# zovi-labs

A monorepo for machine learning pipelines (Kedro), agentic workflows (LangGraph),
the applications that expose them, shared code, and deployment tooling.

## Layout

| Folder        | What lives there                                                   |
|---------------|--------------------------------------------------------------------|
| `pipelines/`  | One Kedro project holding every ML pipeline family                 |
| `agents/`     | LangGraph workflows, one folder per agent, and what they share     |
| `apps/`       | User-facing apps (FastAPI services first, UIs later)               |
| `shared/`     | `workflows_shared`: settings, logging, data access, model clients  |
| `deploy/`     | Docker Compose, CI/CD helpers, infra                               |
| `docs/`       | Design notes and decisions                                         |

Each project is its own package with its own `pyproject.toml`. Projects may import
from `shared/` only, never from each other. Agents also share [`agents/common/`](agents/common/README.md). See [CLAUDE.md](CLAUDE.md) for the full rules.

## Prerequisites

- [uv](https://docs.astral.sh/uv/) (installs Python 3.11+ for you)
- [Docker](https://docs.docker.com/get-docker/) with Docker Compose
- `make`

## Quickstart

```bash
cp .env.example .env   # then fill in real values
make setup             # install all packages, dev tools and pre-commit hooks
make test              # run the test suite
```

Secrets go in `.env`. Other settings are in Kedro-style `conf/` folders:
[`agents/conf/`](agents/README.md#configuration) and `pipelines/conf/`. In both, `base/` is committed
and your own values go in the git-ignored `local/`.

`make test` runs the tests on two workers. Use `make test PYTEST_WORKERS=4` if you have the memory (about
700 MB each), or `PYTEST_WORKERS=0` to run them one at a time. Tests that share a slow
fixture, or something outside the process, need the same `xdist_group` marker, which keeps them on one
worker. `postgres` tests get it from `conftest.py`.

Other commands: `make lint` (ruff + pyright) and `make fmt` (format and auto-fix).

Pipelines: `make forecast-daily`, `make forecast-m5`, `make forecast-monthly` and
`make forecast-tourism` run the [forecasting pipeline](pipelines/src/ml_pipelines/forecasting/README.md) (add
`USE_FEATURES=false` for univariate, `FREQUENCY=monthly` for M5 monthly).

## Branching model

```
feature/* ──PR──▶ develop ──release merge──▶ master (production)
```

- `develop` is the main development branch and the default branch.
- `master` is production. It is only updated by merging `develop` for a release.
  Never commit to `master` directly.
- Create small feature branches off `develop` and open pull requests into `develop`.
- CI runs lint and tests on every pull request into, and every push to, `develop` and `master`.

## Adding a project

**A Kedro pipeline**

`pipelines/` is a single Kedro project, so a new pipeline is a new family inside it (no new
workspace member or CI job). See [pipelines/README.md](pipelines/README.md).

**A LangGraph agent**

1. Create `agents/<name>/` with its own `pyproject.toml` and the standard files
   (`graph.py`, `state.py`, `nodes.py`, `tools.py`, `prompts/`, `tests/`).
2. Run `make setup`.
3. Add a README and a CI path filter. See [agents/README.md](agents/README.md).

Apps follow a similar pattern. See [apps/README.md](apps/README.md).

## License

[MIT](LICENSE). Datasets that the pipelines download keep their own licenses.
