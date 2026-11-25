# pipelines/

Machine learning pipelines built with **Kedro**, one folder per pipeline.
Kedro is required here: no plain scripts or other orchestrators.

## Pipelines

| Project | What it does |
|---|---|
| [`forecasting/`](forecasting/README.md) | Config-driven multi-library forecasting (statsforecast, mlforecast) with diagnostics, backtesting, champion selection, hierarchical reconciliation (hierarchicalforecast), daily and monthly frequencies, quantile forecasts and MLflow tracking. `make forecast-daily`, `make forecast-m5`, `make forecast-monthly`, `make forecast-tourism`. |

## Adding a pipeline

1. From this folder, run `uvx kedro new` and name the project (e.g. `churn_model`).
2. Make sure the project's `pyproject.toml` requires Python 3.11+ and, if needed,
   depends on `workflows_shared` (add `[tool.uv.sources] workflows_shared = { workspace = true }`).
3. Register it in the root `pyproject.toml` under `[tool.uv.workspace].members`
   (e.g. `"pipelines/churn_model"`), then run `make setup`.
4. Put config and the catalog in `conf/`. Parameters go in `conf/base/parameters.yml`.
   Local data lives in `data/`, which is git-ignored.
5. Keep nodes as pure functions with unit tests.
6. Add a README (what it does, how to run it, how to test it) and a CI path filter
   in `.github/workflows/ci.yml`.
