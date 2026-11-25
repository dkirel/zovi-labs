# pipelines/

One **Kedro** project (package `ml_pipelines`) that holds every machine learning pipeline in
this repo. Each kind of pipeline is a *family*: a subpackage with its own Kedro pipelines,
config and tests. Kedro is required here: no plain scripts or other orchestrators.

## Families

| Family | What it does | Docs |
|---|---|---|
| `forecasting` | Config-driven multi-library forecasting (statsforecast, mlforecast) with diagnostics, backtesting, champion selection, hierarchical reconciliation (hierarchicalforecast), daily and monthly frequencies, quantile forecasts and MLflow tracking. | [README](src/ml_pipelines/forecasting/README.md) |

## Layout

```
pipelines/
├── pyproject.toml                 # one package, one dependency set for all families
├── Dockerfile                     # built from the repo root
├── conf/
│   ├── base/
│   │   ├── mlflow.yml             # project-wide (kedro-mlflow)
│   │   └── forecasting/           # catalog.yml + parameters*.yml of the family
│   └── local/                     # git-ignored overrides (credentials, MLflow server, ...)
├── data/                          # git-ignored local data
├── src/ml_pipelines/
│   ├── settings.py                # Kedro settings and hooks
│   ├── pipeline_registry.py       # registers every family (FAMILIES)
│   └── forecasting/               # family code: domain modules + pipelines/<stage>/
└── tests/
    ├── test_pipeline_registry.py
    └── forecasting/
```

Kedro loads `catalog*` and `parameters*` files from any subfolder of `conf/base/`, so each
family keeps its config in its own folder.

## Running

From the repo root, the make targets run the families (`make forecast-daily`, `make forecast-m5`,
`make forecast-monthly`, `make forecast-tourism`). From this folder:

```bash
uv run kedro run -p forecasting                     # a whole family
uv run kedro run -p forecasting.diagnostics         # one stage of a family
uv run kedro run                                    # every family
```

## Testing

```bash
make test                                # everything, from the repo root
uv run pytest pipelines                  # this project
uv run pytest pipelines/tests/forecasting  # one family
```

## Adding a family

1. Create `src/ml_pipelines/<family>/` with a `pipelines/` subpackage: one folder per stage
   (`nodes.py`, `pipeline.py` with `create_pipeline()`, as `kedro pipeline create` generates),
   and a `create_pipelines()` in `pipelines/__init__.py` returning `{stage: pipeline}` in run order.
2. Register it in `FAMILIES` in `src/ml_pipelines/pipeline_registry.py`.
3. Put its catalog and parameters in `conf/base/<family>/`. Parameter keys and catalog entries
   are one namespace across the project: put the family's parameters under a top-level key named
   after it, and prefix its catalog entries and data paths.
4. Add its dependencies to `pyproject.toml` and run `make setup`.
5. Keep nodes as pure functions with unit tests in `tests/<family>/`.
6. Add a README next to its code and a row to the table above.
7. Families never import each other. Code two families need goes in `src/ml_pipelines/common/`.

No workspace or CI change is needed: CI already tests everything under `pipelines/`.
