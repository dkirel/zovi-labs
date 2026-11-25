# 0001: One adapter per forecasting library, a standard frame, and a forecast contract

## Context

The forecasting pipeline (`pipelines/src/ml_pipelines/forecasting`) has to compare models from several libraries
(statsforecast, mlforecast today; others later) over 100+ series and their hierarchy aggregates.
The future optimization pipeline will consume its forecasts, including quantiles. Without a
boundary, metrics, selection, reconciliation and reporting would end up coupled to each library's
output format.

## Decision

- **`ForecastBackend` protocol** (`models/base.py`) with `cross_validate(df, h, n_windows, X=None)`
  and `forecast(df, h, X_future=None)`, plus `fitted=True` / `fitted_values()` for in-sample
  predictions (needed by MinTrace reconciliation) and a `failures` frame.
- **One adapter per library, not per model.** Each adapter fits every series and model of its
  library in one vectorized call. A registry maps `backend:` names in `parameters_models.yml` to
  adapters; `auto` params are resolved in code from the active frequency.
- **Standard long frame** returned by every adapter:
  `unique_id, ds, cutoff, model, y, yhat` + quantile and interval columns generated from config.
  Metrics, selection, reporting (and, later, reconciliation) consume only this frame and never
  import a forecasting library (enforced by a test).
- **Failure isolation**: on a failed vectorized call, retry per model, then bisect series to
  isolate the failing ones. This path runs only on errors.
- **Forecast contract** (`schemas.contract_schema`, documented in the project README), versioned
  with `contract_version`. Later versions may add rows (hierarchy levels, reconciliation methods)
  but not rename or remove columns.

## Consequences

- Adding a library is one adapter file, a registry entry, and passing the contract and leakage
  tests, which run against every registered backend with and without features.
- Quantiles are derived from symmetric interval bounds (`q50 = yhat`). Models with asymmetric
  native quantiles would need the adapter to fill quantile columns directly, without changing
  the contract.
- On the error path, a global model (LightGBM) retried on a subset of series is trained on that
  subset only.
