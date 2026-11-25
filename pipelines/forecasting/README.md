# forecasting

A config-driven, multi-library time-series forecasting pipeline built with Kedro.
It ingests long-format series (`unique_id, ds, y` plus optional known-future features), profiles
every series, backtests several models from several libraries, picks a champion per series,
forecasts with quantiles and intervals, and writes a stable **forecast contract** for downstream
pipelines (e.g. inventory optimization). Every run is tracked in MLflow.

Status: daily frequency, flat series. Hierarchies (aggregation and reconciliation) and monthly
frequency are designed into the interfaces and land next (see [Roadmap](#roadmap)).

## Quickstart

From the repo root:

```bash
make setup                               # install the workspace
make forecast-daily                      # synthetic daily data, with the promo feature
make forecast-daily USE_FEATURES=false   # same data, univariate
make forecast-m5                         # M5 FOODS subset (~100 series); downloads once into data/01_raw
make forecast-m5 SKIP_PREP=true          # start at ingestion, reusing data/01_raw from an earlier run
mlflow ui --backend-store-uri sqlite:///pipelines/forecasting/mlflow.db   # browse runs
```

Or from this folder: `uv run kedro run --params "dataset=synthetic,frequency=daily,use_features=true"`.
Any single stage runs with `kedro run -p <pipeline>`, and `kedro run --from-nodes validate_inputs`
skips data preparation (what `SKIP_PREP=true` does).

How long a run should take: see [`docs/benchmarks/forecasting-runtimes.md`](../../docs/benchmarks/forecasting-runtimes.md)
(per-node and per-model timings on real M5 data). Add a row there after a full run.

Outputs land in git-ignored `data/`, partitioned per run as
`data/<layer>/<dataset>/<frequency>/<features|univariate>/`. The partition comes from the same
resolved run config the nodes use (`parameters*.yml`, `conf/local` and `--params`), so changing
the run selectors in a parameters file moves the outputs too. `features` means features are
actually used: a dataset that declares none is always `univariate`.

| Output | Path |
|---|---|
| Forecast contract | `07_model_output/.../forecasts.parquet` |
| Leaderboard (per series × model) | `07_model_output/.../leaderboard.parquet` |
| Metrics per series × model × window | `07_model_output/.../metrics_by_window.parquet` |
| Diagnostics, summary, failures, ingestion report | `08_reporting/.../*.parquet` |
| Plots | `08_reporting/.../diagnostics/*.png`, `08_reporting/.../forecasts/*.png` |

## Pipelines

`kedro run` runs them all in order. Each one also runs alone (`kedro run -p <name>`) from the
Parquet outputs of the previous one.

| Pipeline | What it does |
|---|---|
| `data_preparation` | Loads the dataset source into raw Parquet: target, features covering the horizon, series metadata. |
| `data_ingestion` | Pandera validation, leading-zero trimming, explicit gap filling, resampling, history checks, hierarchy tags, future-features frame. |
| `diagnostics` | One row per series: length, % zeros/missing, outliers, ADI/CV² and Syntetos-Boylan class, STL trend/seasonal strength, dominant period, ADF/KPSS, lumpiness/stability, spectral entropy, feature correlations, recommended model families. Computed in parallel with joblib. |
| `model_evaluation` | Rolling-origin backtests (one vectorized call per library), metric registry, per-series leaderboard with metric fallback. |
| `forecasting` | Refits every model on full history, forecasts the horizon, marks `is_champion`/`rank`, writes the contract. |
| `reporting` | Summary table, forecast plots, headline metrics; logs everything to one MLflow run tagged with dataset, frequency and feature mode. |

Design rules: no Python loops over series in modeling or evaluation (vectorized library calls
and groupby operations only); a failing series × model is logged and skipped, never fatal; no
parameters in code (everything is in `conf/base/`).

Failures are handled in two layers, both recorded in `failures.parquet` (`unique_id, model,
stage, error`):
1. **Up front:** each adapter knows how much training data each model needs
   (`min_train_length`): conformal intervals need `conformal_windows × h + 1` points, mlforecast
   needs `max_lag + 1` (plus `conformal_windows × h` with intervals), and seasonal models need a
   full season. A (series, model) pair whose training data in the earliest backtest fold is
   shorter is skipped before calling the library, with an `insufficient history: …` reason. The
   series still gets every model it can support. When every series fits every model, each
   library runs as a single call.
2. **Unexpected errors:** if a library call still raises, it is retried per model, and then the
   series set is bisected to isolate the failing series.

## Configuration

All parameters live in `conf/base/`. The run selectors are in `parameters.yml` and can be
overridden per run with `--params`:

| File | Contents |
|---|---|
| `parameters.yml` | `dataset`, `frequency`, `use_features`, ingestion options (trimming, gap filling, short-history policy), interval method, failure isolation, `n_jobs` |
| `parameters_datasets.yml` | Synthetic generator settings, M5 subset, Favorita stub |
| `parameters_features.yml` | Known-future features per dataset and their `agg` |
| `parameters_frequency.yml` | Frequencies: `freq`, `horizon`, `season_length`, backtest windows |
| `parameters_models.yml` | Models: `backend`, `class`, `params`, optional `features`, `frequencies` |
| `parameters_metrics.yml` | Enabled metrics, primary selection metric, tie-breaker |
| `parameters_output.yml` | Quantiles, interval levels, clipping, contract version |
| `parameters_hierarchy.yml` | Hierarchy levels and reconciliation methods (`enabled: false` for now) |
| `parameters_diagnostics.yml` | Thresholds and recommendation rules |
| `parameters_reporting.yml` | Plot sample |
| `mlflow.yml` | kedro-mlflow: local SQLite tracking (`mlflow.db`) and `mlruns/` artifacts |

Put machine-specific overrides (e.g. an MLflow server) in `conf/local/`, which is git-ignored.

## How to

### Plug in a real dataset

1. Write a loader in `src/forecasting/datasets/` that returns `SourceData`:
   - `target`: `unique_id, ds, y`, history only.
   - `features`: `unique_id, ds` plus one column per feature, covering history **and** the forecast
     horizon (only `unique_id, ds` if there are no features).
   - `series_meta`: `unique_id` plus hierarchy columns. Use `"/".join(<hierarchy values>)` as the
     bottom-level `unique_id` so ids match the hierarchy aggregation that comes later.
2. Register it in `datasets/sources.py` with `@register_source("<name>")`. The loader receives
   `parameters_datasets.yml[<name>]`, the run config and the raw cache dir (`data/01_raw`).
3. Add its features (or `[]`) to `parameters_features.yml`, then
   `kedro run --params dataset=<name>`.

M5 is downloaded once from `datasets.m5.download_url` (default: the `raw.githubusercontent.com`
mirror, since some proxies refuse datasetsforecast's `github.com/.../raw/...` URL) into
`data/01_raw/m5/m5/datasets/`. To load it by hand, unzip `m5.zip` there. The last `holdout_periods` days of sales are cut from the target, so the real calendar
and price data cover the forecast horizon. The default `auto` uses the horizon, and an explicit
value shorter than the horizon is rejected.

The Favorita entry is a stub that shows where this goes.

### Run with or without features

Features are declared per dataset in `parameters_features.yml`. An empty list, or no entry,
means a pure univariate run. All declared features must be **known in the future**: the pipeline
builds a future-features frame for the full horizon and fails loudly if any series is missing a
step or a value. To compare with and without features on the same data, pass `use_features=false`
(or `make forecast-daily USE_FEATURES=false`). Outputs and MLflow runs are kept apart by the
`features`/`univariate` path segment and the `use_features` tag.

Adapters pass exogenous data to a library only when features are in use. Models that support
exog (AutoARIMA, LightGBM) use it automatically; the rest ignore it.

### Add a model

Add an entry to `parameters_models.yml`:

```yaml
- name: auto_theta
  backend: statsforecast
  class: AutoTheta
  params: {season_length: auto}   # `auto` is resolved from the active frequency
  frequencies: [daily]            # optional
```

`auto` works for params with a resolver in `models/registry.py` (`AUTO_RESOLVERS`:
`season_length`, `seasonality`, `season_lengths`, `h`); any other `auto` param raises a clear
error. For mlforecast, `class` is a dotted import path (e.g. `sklearn.linear_model.Ridge`), and
`features: {lags: [...], date_features: [...]}` configures its feature engineering. Models
without native intervals (TSB, Croston, …) automatically get conformal intervals.

`use_exog: false` keeps a model univariate in runs that use features. This is useful when exog
costs more than it gives: on M5, AutoARIMA with exog took about twice as long for no
measurable gain. Exog and non-exog models run in separate library calls.

AutoARIMA ships with a reduced order search (`approximation: true`, `max_p/q: 2`,
`max_P/Q: 1`). On M5 that was about 10× faster than the full search for about 2% worse MASE,
and a commented `auto_arima_full` entry restores the full search.

**Conformal intervals** (`intervals.conformal_windows`, default 10) are calibrated from that
many past forecast errors per horizon step. With `n` windows, coverage is only guaranteed up to
the `n/(n+1)` level: 10 covers the 80% bounds that `q10`/`q90` come from, but not 95% (that needs
19, and a warning is logged at the start of the run). More windows cost data and time:
conformal models need `conformal_windows × h + 1` training points (shorter series skip them),
and LightGBM trains `1 + conformal_windows` times per fit. Models with native intervals
(AutoARIMA, AutoETS, the naives) are unaffected.

### Add a library

1. Create `src/forecasting/models/<lib>_backend.py` with a class that implements
   `ForecastBackend` (see `models/base.py`) and is decorated with `@register_backend`. Subclass
   `BackendBase` (in `models/_common.py`) for shared bookkeeping, fit all series in one vectorized
   call, and convert outputs with `wide_to_standard`. Wrap calls in `run_isolated` so failures are
   isolated per model and series.
2. Import the module in `available_backends()` in `models/registry.py`.
3. Use `backend: <lib>` in `parameters_models.yml`.
4. Make `tests/models/test_backend_contract.py` and `tests/models/test_leakage.py` pass. They run
   automatically against every registered backend, with and without features.

Only adapters may import forecasting libraries; `tests/test_architecture.py` enforces this.

### Add a metric

Write a function in `metrics/registry.py` that takes the backtest frame (with a `_key` column
per series × model × window) and returns a frame indexed by `_key`. Decorate it with
`@register_metric(name, direction, description)`, where direction is `min`, `abs_min` or `info`
(info metrics aren't used for ranking). Then add it to `metrics.enabled`. Built in: `mae`,
`rmse`, `smape`, `wape`, `mase`, `bias`, `coverage` (per interval level) and `pinball` (mean over
quantiles).

Selection: models are ranked per series by `metrics.primary` (default MASE) averaged over
windows, with `metrics.tie_breaker` (default WAPE) breaking ties. If the primary metric is
undefined or infinite for a series (e.g. MASE when the seasonal-naive error is zero), that whole
series is ranked by the tie-breaker instead. This is logged, and `selection_metric` records which
metric was used.

### Add a frequency

Config only. Add an entry to `parameters_frequency.yml`, e.g.
`weekly: {freq: W-MON, horizon: 13, season_length: 52, backtest: {n_windows: 3, step_size: 13}}`,
and run with `--params frequency=weekly` (with data at that frequency). Every series needs at
least `h + step_size × (n_windows − 1) + 2 × season_length` observations after trimming (this
equals `horizon × n_windows + 2 × season_length` when `step_size == horizon`). Shorter series are
dropped or flagged (`ingestion.short_history`) and listed in the ingestion report. Models that
need more training data are skipped per series up front (see the design rules above). Resampling
from a finer source frequency (e.g. daily → monthly, target summed and features by their `agg`)
lands with the monthly work.

### Configure the hierarchy

`parameters_hierarchy.yml` holds the levels (top to bottom), reconciliation methods and
selection level. It stays at `enabled: false` until hierarchy support lands; every output row
currently has `hier_level = "bottom"`. Datasets already provide `series_meta` with the hierarchy
columns, and bottom-level ids follow the `state/store/dept/item` convention.

## Forecast output contract

`forecasts.parquet`, validated with pandera (`schemas.contract_schema`) and logged to MLflow under
`forecasts/`. There is one row per series × model × timestamp; every model is kept, so filter
`is_champion` for the selected forecast. Column order is stable. New contract versions may add
rows (e.g. other hierarchy levels and reconciliation methods), but not rename or remove columns.

| Column | Type | Meaning |
|---|---|---|
| `unique_id` | string | Series id (bottom level: `state/store/dept/item`) |
| `ds` | datetime64[ns] | Forecast timestamp |
| `hier_level` | string | Hierarchy level; `bottom` for flat series |
| `model` | string | Model name from `parameters_models.yml` |
| `reconciliation_method` | string | `none` for base forecasts |
| `is_champion` | bool | Selected model for this series |
| `rank` | int64 | 1 = champion; ordered by backtest selection metric |
| `yhat` | float64 | Point forecast (mean) |
| `q10`, `q50`, `q90`, … | float64 | One column per `output.quantiles` (`q{100·q}`) |
| `lo_80`, `hi_80`, `lo_95`, `hi_95`, … | float64 | Bounds per `output.interval_levels` |
| `forecast_origin` | datetime64[ns] | Last history timestamp of the series |
| `frequency` | string | Frequency name, e.g. `daily` |
| `dataset` | string | Dataset name |
| `contract_version` | string | `1.0` |

Notes:
- Quantiles come from interval bounds: `q` < 0.5 is the lower bound of level `100·(1−2q)`, `q` > 0.5 is the
  upper bound of level `100·(2q−1)`, and `q50 = yhat` (both libraries produce symmetric intervals).
- Values are monotone (`lo_95 ≤ lo_80 ≤ yhat ≤ hi_80 ≤ hi_95`, quantiles non-decreasing) and
  clipped at 0 when `output.clip_negative` is true.
- If a backtest champion fails at forecast time, the next-ranked model is promoted and a warning
  is logged.

The `ForecastBackend` standard frame (`unique_id, ds, cutoff, model, y, yhat` + the same
quantile/interval columns) is the internal contract between adapters and everything downstream.

## Testing

```bash
make test                          # everything, from the repo root
uv run pytest pipelines/forecasting
```

All tests use the synthetic generator and never touch the network (a fixture blocks
non-loopback sockets). They cover every node, the metric registry and fallback, leading-zero
trimming, `auto` resolution, the adapter contract and leakage checks (every backend, with and
without features), failure isolation, the M5 mapping (on fake frames) and a full `KedroSession`
run with and without features, including the MLflow run.

## Roadmap

Next PR (`feature/forecasting-hierarchy-monthly`): hierarchy aggregation with
hierarchicalforecast, base forecasts at every level, reconciliation (BottomUp, TopDown,
MinTrace OLS/shrink) including backtests and probabilistic reconciliation, per-level
leaderboards and reporting, daily-to-monthly resampling, M5 monthly and Tourism Large datasets,
and `make forecast-monthly` / `make forecast-tourism`.
