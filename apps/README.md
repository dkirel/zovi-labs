# apps/

User-facing applications that expose pipelines and agents: FastAPI services first, UIs later.

## Adding an app

1. Create `apps/<name>/` with its own `pyproject.toml` (Python 3.11+) and dependencies.
   Depend on `workflows_shared` via `[tool.uv.sources] workflows_shared = { workspace = true }`
   if you need shared code. Never import another project directly.
2. Add a `Dockerfile` next to the code, written to be built from the repo root
   (`docker build -f apps/<name>/Dockerfile .`) so `shared/` is included.
3. Register it in the root `pyproject.toml` under `[tool.uv.workspace].members`, then run `make setup`.
4. Add a service for it in `deploy/docker-compose.yml` if it should run locally with others.
5. Add a README (what it does, how to run it, how to test it) and a CI path filter
   in `.github/workflows/ci.yml`.
