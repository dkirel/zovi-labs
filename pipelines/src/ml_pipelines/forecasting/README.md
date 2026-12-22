# forecasting

One pipeline family of the [`pipelines/` Kedro project](../../../README.md). Code lives in this
folder (`src/ml_pipelines/forecasting/`), config in `conf/base/forecasting/`, tests in
`tests/forecasting/` (paths relative to `pipelines/`).

A config-driven, multi-library time-series forecasting pipeline built with Kedro.
It ingests long-format series (`unique_id, ds, y` plus optional known-future features), resamples
them to the run frequency, builds every level of a hierarchy, profiles every series, backtests
several models from several libraries at every level, picks a champion per series, reconciles the
champions so the forecasts add up across the hierarchy, forecasts with quantiles and intervals, and
writes a stable **forecast contract** for downstream pipelines (e.g. inventory optimization).
Every run is tracked in MLflow.

Configured frequencies: daily, weekly, and monthly (monthly can be rolled up from daily data).
Each dataset/frequency combination must provide enough history. Weekly history is configured for
synthetic, M5, and Food Demand; M5 requires a univariate weekly run because its future features do
not cover the 10-week horizon. Other sources need appropriate history and known-future features.
Hierarchies: any number of levels, strictly hierarchical or grouped.

## Quickstart

From the repo root:

```bash
make setup                               # install the workspace
make forecast-daily                      # synthetic daily data, with the promo feature
make forecast-daily USE_FEATURES=false   # same data, univariate
make forecast-m5                         # M5 FOODS subset (~100 series); downloads once into data/01_raw
make forecast-m5 SKIP_PREP=true          # start at ingestion, reusing data/01_raw/m5/<frequency> from an earlier run
make forecast-monthly                    # synthetic daily data rolled up to monthly
make forecast-m5 FREQUENCY=monthly USE_FEATURES=false   # M5 rolled up to monthly
make forecast-tourism                    # Tourism Large: monthly, grouped hierarchy, no features
make forecast-food-demand                # Kaggle meal orders: weekly, top 10 centers/meals; rolling backtest metrics
make forecast-food-demand FOOD_HOLDOUT=0 # forecast Kaggle's unlabeled weeks 146-155
make forecast-m5 HIERARCHY=false         # any target: flat bottom-level series only
mlflow ui --backend-store-uri sqlite:///pipelines/mlflow.db   # browse runs
```

Or from `pipelines/`: `uv run kedro run -p forecasting --params "dataset=synthetic,frequency=daily,use_features=true,hierarchy.enabled=true"`.
The hierarchy is off in `conf/base/forecasting` (flat series); the make targets turn it on
(`HIERARCHY=true` by default).
Note: `-p forecasting` now runs the whole family; the final stage alone is
`-p forecasting.forecast` (it used to be `-p forecasting`).
Any single stage runs with `kedro run -p forecasting.<stage>`, and `kedro run -p forecasting --from-nodes validate_inputs`
skips data preparation (what `SKIP_PREP=true` does).

How long a run should take: see [`docs/benchmarks/forecasting-runtimes.md`](../../../../docs/benchmarks/forecasting-runtimes.md)
(per-node and per-model timings on real M5 data). Add a row there after a full run.

Outputs land in git-ignored `pipelines/data/`, partitioned per run as
`data/<layer>/<dataset>/<frequency>/<features|univariate>/`. The partition comes from the same
resolved run config the nodes use (`parameters*.yml`, `conf/local` and `--params`), so changing
the run selectors in a parameters file moves the outputs too. `features` means features are
actually used: a dataset that declares none is always `univariate`.

| Output | Path |
|---|---|
| Forecast contract | `07_model_output/.../forecasts.parquet` |
| Leaderboard (per series × model) | `07_model_output/.../leaderboard.parquet` |
| Metrics per series × model × window | `07_model_output/.../metrics_by_window.parquet` |
| Reconciliation leaderboard (per hierarchy level × method) | `07_model_output/.../reconciliation_leaderboard.parquet` |
| Reconciliation metrics per node × method × window | `07_model_output/.../reconciliation_metrics.parquet` |
| Actual-vs-forecast plots for rolling backtest windows | `08_reporting/.../backtests/*.png` |
| History of every node, hierarchy tags, summing matrix | `03_primary/.../{history,hierarchy_tags,summing_matrix}.parquet` |
| Diagnostics, summary, reconciliation summary, failures, ingestion report | `08_reporting/.../*.parquet` |
| Plots | `08_reporting/.../diagnostics/*.png`, `08_reporting/.../forecasts/*.png` |

## Pipelines

`kedro run -p forecasting` runs them all in order. Each one also runs alone
(`kedro run -p forecasting.<name>`) from the
Parquet outputs of the previous one.

| Pipeline | What it does |
|---|---|
| `data_preparation` | Loads the dataset source into raw Parquet: target, features covering the horizon, series metadata. |
| `data_ingestion` | Pandera validation, leading-zero trimming, explicit gap filling, resampling to the run frequency (target summed, features by `agg`), history checks, hierarchy aggregation (every node of every level, summing matrix, tags), future-features frame for every node. |
| `diagnostics` | One row per series (every node of every level): length, % zeros/missing, outliers, ADI/CV² and Syntetos-Boylan class, STL trend/seasonal strength, dominant period, ADF/KPSS, lumpiness/stability, spectral entropy, feature correlations, recommended model families. Computed in parallel with joblib. |
| `model_evaluation` | Rolling-origin backtests of every node with every model (one vectorized call per library), metric registry, per-series leaderboard with metric fallback; then reconciliation backtests: each window's per-node champions reconciled with every method, scored with the same metrics, and a leaderboard per hierarchy level × method that selects the method. |
| `forecast` | Refits every model on full history, forecasts the horizon, reconciles the champions with the selected method, marks `is_champion`/`rank`, writes the contract (base and reconciled rows). |
| `reporting` | Summary table, reconciliation summary per level, forecast plots per level, headline metrics; logs everything to one MLflow run tagged with dataset, frequency, feature mode and hierarchy. |

Design rules: no Python loops over series in modeling or evaluation (vectorized library calls
and groupby operations only); a failing series × model is logged and skipped, never fatal; no
parameters in code (everything is in `conf/base/forecasting/`).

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

All parameters live in `conf/base/forecasting/`. The run selectors are in `parameters.yml` and can be
overridden per run with `--params`:

| File | Contents |
|---|---|
| `parameters.yml` | `dataset`, `frequency`, `source_frequency`, `use_features`, ingestion options (trimming, gap filling, short-history policy), interval method, failure isolation, `n_jobs` |
| `parameters_datasets.yml` | Synthetic generator, M5 subset, Tourism Large, Favorita stub; each dataset's `source_frequency` and per-frequency `frequency_overrides` |
| `parameters_features.yml` | Known-future features per dataset and their `agg` |
| `parameters_frequency.yml` | Frequencies: `freq`, `horizon`, `season_length`, backtest windows |
| `parameters_models.yml` | Models: `backend`, `class`, `params`, optional `features`, `frequencies` |
| `parameters_metrics.yml` | Enabled metrics, primary selection metric, tie-breaker |
| `parameters_output.yml` | Quantiles, interval levels, clipping, contract version |
| `parameters_hierarchy.yml` | Hierarchy levels (per dataset), reconciliation methods, selection level, probabilistic method |
| `parameters_diagnostics.yml` | Thresholds and recommendation rules |
| `parameters_reporting.yml` | Plot sample (per hierarchy level) |
| `mlflow.yml` | kedro-mlflow: local SQLite tracking (`mlflow.db`) and `mlruns/` artifacts |

Put machine-specific overrides (e.g. an MLflow server) in `conf/local/`, which is git-ignored.

## How to

### Plug in a real dataset

1. Write a loader in `src/ml_pipelines/forecasting/datasets/` that returns `SourceData`:
   - `target`: `unique_id, ds, y`, history only.
   - `features`: `unique_id, ds` plus one column per feature, covering history **and** the forecast
     horizon (only `unique_id, ds` if there are no features).
   - `series_meta`: `unique_id` plus hierarchy columns. The bottom-level `unique_id` must be
     `"/".join(<bottom-level hierarchy values>)` (e.g. `CA/CA_1/FOODS_1/FOODS_1_001`), which is
     how `hierarchicalforecast.aggregate` names nodes; ingestion checks this.
   - Features must cover the horizon in *source* periods: use `run.source_future_periods`, which
     also covers a coarser run frequency after resampling.
2. Register it in `datasets/sources.py` with `@register_source("<name>")`. The loader receives
   `parameters_datasets.yml[<name>]` (without the pipeline keys `source_frequency` and
   `frequency_overrides`, with the overrides for the run frequency applied), the run config and
   the raw cache dir (`data/01_raw`).
3. In `parameters_datasets.yml`, set its `source_frequency`. Add its features (or `[]`) to
   `parameters_features.yml` and, if its hierarchy columns differ from the default levels, add
   `hierarchy.datasets.<name>.levels`. Then `kedro run -p forecasting --params dataset=<name>`.

M5 is downloaded once from `datasets.m5.download_url` (default: the `raw.githubusercontent.com`
mirror, since some proxies refuse datasetsforecast's `github.com/.../raw/...` URL) into
`data/01_raw/m5/m5/datasets/`. To load it by hand, unzip `m5.zip` there. The last `holdout_periods` days of sales are cut from the target, so the real calendar
and price data cover the forecast horizon. The default `auto` uses the horizon, and an explicit
value shorter than the horizon is rejected (0 disables the holdout).

**M5 monthly** keeps all ~64 months of history (`frequency_overrides.monthly`), because monthly
needs 60. Weekly M5 also keeps all daily history (`frequency_overrides.weekly`) so it has enough
weeks for backtesting and annual seasonality. M5 has only 28 days of future prices and calendar,
which cannot cover weekly or 12-month horizons, so weekly/monthly M5 runs are univariate:
`make forecast-m5 FREQUENCY=weekly USE_FEATURES=false` or
`make forecast-m5 FREQUENCY=monthly USE_FEATURES=false` (with features the run stops at the
future-features check, by design).

**Tourism Large** (304 monthly series, 1998–2016, no features) is downloaded once from
`datasets.tourism.download_url` into `data/01_raw/tourism/`. Its codes (`AAAHol` = state A,
zone AA, region AAA, purpose Holiday) become `state, zone, region, purpose` columns and ids such
as `A/AA/AAA/Hol`; the archive's own aggregates are rebuilt by the pipeline. Its hierarchy is
grouped (geography × purpose): see `hierarchy.datasets.tourism.levels`.

**Food Demand Forecasting** is downloaded once from Kaggle into `data/01_raw/food_demand/`.
It contains weekly meal orders by fulfillment center (training weeks 1–145 and unlabeled test
weeks 146–155), plus meal and center metadata. The default configuration selects the 10 highest-
volume centers and meals (up to 100 center-meal combinations) and uses price/promotion/center-area
features. The final 10 labeled weeks are excluded from model fitting so their known covariates
cover the forecast horizon; those held-out targets are not currently scored. Reported metrics and
plots come from rolling-origin backtests, and champion selection uses those same backtests.
Results are stored under
`data/07_model_output/food_demand/weekly/features/` and `data/08_reporting/food_demand/weekly/features/`.
Set `FOOD_CENTERS` and `FOOD_MEALS` to change the subset. The Kaggle test data has no labels, so
`make forecast-food-demand FOOD_HOLDOUT=0` instead trains through week 145 and forecasts weeks
146–155; those forecasts cannot be scored locally without the hidden Kaggle labels. The dataset
uses Kaggle's public download endpoint; if it becomes restricted, download the dataset manually
and place its four CSVs (`train.csv`, `test.csv`, `meal_info.csv`, and
`fulfilment_center_info.csv`) in `pipelines/data/01_raw/food_demand/`.
The dataset page identifies its license as Open Database License (ODbL); review its terms before
redistributing the data.
The reporting output includes actual-versus-champion forecast plots for each rolling backtest
window under `data/08_reporting/food_demand/weekly/features/backtests/`. All datasets now include
these plots. Kaggle provides week numbers but no calendar dates, so its plots use labels such as
`W135`, not calendar years; the dataset cannot substantiate a claim such as “2025 actuals” without
a separate date mapping.

The Favorita entry is a stub that shows where this goes.

### Run with or without features

Features are declared per dataset in `parameters_features.yml`. An empty list, or no entry,
means a pure univariate run. All declared features must be **known in the future**: the pipeline
builds a future-features frame for the full horizon and fails loudly if any series is missing a
step or a value. To compare with and without features on the same data, pass `use_features=false`
(or `make forecast-daily USE_FEATURES=false`). Outputs and MLflow runs are kept apart by the
`features`/`univariate` path segment and the `use_features` tag.

With a hierarchy, features are aggregated to every node with their `agg` (e.g. `sell_price: mean`,
`snap: sum`), and with resampling they are rolled up to the run frequency the same way.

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

1. Create `src/ml_pipelines/forecasting/models/<lib>_backend.py` with a class that implements
   `ForecastBackend` (see `models/base.py`) and is decorated with `@register_backend`. Subclass
   `BackendBase` (in `models/_common.py`) for shared bookkeeping, fit all series in one vectorized
   call, and convert outputs with `wide_to_standard`. Wrap calls in `run_isolated` so failures are
   isolated per model and series.
2. Import the module in `available_backends()` in `models/registry.py`.
3. Use `backend: <lib>` in `parameters_models.yml`.
4. Make `tests/forecasting/models/test_backend_contract.py` and `tests/forecasting/models/test_leakage.py` pass. They run
   automatically against every registered backend, with and without features.

Only adapters may import forecasting libraries; `tests/forecasting/test_architecture.py` enforces this.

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
and run with `--params frequency=weekly` (with data at that frequency and enough history;
synthetic and M5 have weekly history overrides, while Food Demand is natively weekly). Weekly M5
must be univariate because its future covariates cover only 28 days. Every series needs at
least `h + step_size × (n_windows − 1) + 2 × season_length` observations after trimming (this
equals `horizon × n_windows + 2 × season_length` when `step_size == horizon`). Shorter series are
dropped or flagged (`ingestion.short_history`) and listed in the ingestion report. Models that
need more training data are skipped per series up front (see the design rules above).

**Resampling.** When `source_frequency` (by default the dataset's own, e.g. `daily` for M5) is
finer than `frequency`, ingestion resamples: the target is summed and each feature uses its
`agg`; periods are labelled by their start (`MS`, `W-MON`). A period is kept only if every source
period in it is present, so a trailing partial month (data ending mid-month) is dropped and
becomes the first forecast month. The first partial period of a series that launched mid-period
(after trimming leading zeros) is kept: that is real demand. A future period with any missing
source feature value fails the future-features check. The synthetic and M5 sources produce enough
daily history and future features for the monthly horizon (`frequency_overrides.monthly`).

### Configure the hierarchy

```yaml
hierarchy:
  enabled: false                # on via the make targets / --params "hierarchy.enabled=true"
  levels:                       # top to bottom; the last level is the bottom
    - [total]                   # a constant column, added automatically
    - [state_id]
    - [state_id, store_id]
    - [state_id, store_id, dept_id]
    - [state_id, store_id, dept_id, item_id]
  reconciliation: [BottomUp, TopDown, MinTraceOLS, MinTraceShrink]   # also MinTraceWLS
  selection_level: all          # or one level, e.g. total or state_id/store_id
  intervals_method: normality   # normality | bootstrap | permbu
  datasets:                     # per-dataset overrides of any key above
    tourism: {levels: [...]}
```

How it works:
1. **Aggregation** (`data_ingestion.build_hierarchy`): `hierarchicalforecast.aggregate` builds
   every node of every level from the bottom series (target summed, features by `agg`), plus the
   summing matrix `S` and the level tags. A level is named by its columns joined with `/`; that
   name is the `hier_level` of its nodes. Levels may form a grouped structure (e.g. Tourism's
   `[purpose]` and `[state, purpose]`) as long as the bottom level contains every column.
   Constant columns such as `total` are handled for you. Series are extended to a common last
   timestamp so every node shares the forecast origin. The padded tail is always zero ("not
   sold"), whatever `ingestion.gap_fill.target` is, and is counted in the ingestion report's
   `end_padded`. Flat runs keep each series' own end.
2. **Base forecasts**: every node at every level is backtested and forecast with every model;
   the per-series leaderboard picks a champion per node.
3. **Reconciliation backtests** (`model_evaluation.reconcile_backtests`): in each backtest
   window, the per-node champions are reconciled with every configured method, using the
   champions' in-sample fitted values (MinTrace shrinkage and bootstrap intervals need the
   residuals; only the timestamps every node shares are used, since champions from different
   backends start their fitted values at different points). The results are scored with the
   same metric registry, and `reconciliation_leaderboard` ranks the methods and `none`
   (unreconciled) per level and over `all` levels, with each method's gain over `none`. All
   methods are compared on the same windows: a window that couldn't be reconciled is dropped
   for `none` too, and a method that failed in any window is excluded from selection.
4. **Selection**: the best method at `selection_level` by the primary metric (mean over the
   nodes and windows of that level; `all` = every node) is used for the forecasts. If `none` wins,
   the forecasts stay unreconciled.
5. **Forecast** (`forecast.reconcile_forecasts`): the champions' forecasts are reconciled
   with the selected method; the contract gets the reconciled rows next to the base rows.

Details:
- Each method runs in its own library call, so a method that fails (e.g. TopDown needs a strictly
  hierarchical structure, so it fails on Tourism's grouped levels) is logged in
  `reconciliation_failures` and skipped without affecting the others.
- Quantiles and intervals are reconciled with `intervals_method`. TopDown (forecast proportions)
  only supports bootstrap, so it always uses bootstrap (decided from a static map, not from
  library error messages).
- With `output.clip_negative: true` (demand), MinTrace is solved with non-negativity constraints.
  Clipping negative reconciled values afterwards would break coherence. hierarchicalforecast
  supports normality intervals only for non-negative MinTrace, so those are used.
- `metrics_by_window`, `leaderboard`, `series_diagnostics` and `summary` include every node, with
  its `hier_level`. `reconciliation_summary` gives per level the best method, its gain over
  unreconciled, and the selected method.
- Forecast plots are drawn per level (`reporting.plot_sample_size` nodes from each level).

## Forecast output contract

`forecasts.parquet`, validated with pandera (`schemas.contract_schema`) and logged to MLflow under
`forecasts/`. There is one row per series × model × reconciliation method × timestamp, for every
node of every hierarchy level. Every model's base forecast is kept (`reconciliation_method =
none`), plus the selected method's reconciled forecast of each node's champion. **Filter
`is_champion` for the forecast to use:** exactly one row per series and timestamp, the reconciled
forecast when a method was selected, otherwise the base champion. Column order is stable. New
contract versions may add rows, but not rename or remove columns.

**Version 2.0** (this version) keeps the 1.0 columns, but adds reconciled rows. A reconciled row
carries its node's champion `model` and `rank` 1, so `rank == 1` (or `model == <champion>`) can
match two rows per series and timestamp: the base and the reconciled forecast. **`is_champion`
is the only supported selector.** In 1.0, `rank == 1` was equivalent to `is_champion`.

| Column | Type | Meaning |
|---|---|---|
| `unique_id` | string | Node id: level values joined with `/` (`total`, `CA`, `CA/CA_1`, …, `CA/CA_1/FOODS_1/FOODS_1_001`) |
| `ds` | datetime64[ns] | Forecast timestamp (period start, e.g. the 1st of the month) |
| `hier_level` | string | Level name, e.g. `total`, `state_id/store_id`; `bottom` for flat runs |
| `model` | string | Model name from `parameters_models.yml`; on reconciled rows, the node's champion |
| `reconciliation_method` | string | `none` for base forecasts, else the method (e.g. `MinTraceOLS`) |
| `is_champion` | bool | The forecast to use: one row per `unique_id` × `ds` |
| `rank` | int64 | Backtest rank of the model for this series (1 = champion; reconciled rows: 1) |
| `yhat` | float64 | Point forecast (mean) |
| `q10`, `q50`, `q90`, … | float64 | One column per `output.quantiles` (`q{100·q}`) |
| `lo_80`, `hi_80`, `lo_95`, `hi_95`, … | float64 | Bounds per `output.interval_levels` |
| `forecast_origin` | datetime64[ns] | Last history timestamp of the series |
| `frequency` | string | Frequency name, e.g. `daily` |
| `dataset` | string | Dataset name |
| `contract_version` | string | `2.0` |

Notes:
- Quantiles come from interval bounds: `q` < 0.5 is the lower bound of level `100·(1−2q)`, `q` > 0.5 is the
  upper bound of level `100·(2q−1)`, and `q50 = yhat` (both libraries produce symmetric intervals).
- Values are monotone (`lo_95 ≤ lo_80 ≤ yhat ≤ hi_80 ≤ hi_95`, quantiles non-decreasing) and
  clipped at 0 when `output.clip_negative` is true.
- If a backtest champion fails at forecast time, the next-ranked model is promoted and a warning
  is logged.
- The `is_champion` rows are coherent: each aggregate equals the sum of its bottom series (when a
  method was selected). Non-negative MinTrace keeps them coherent with `clip_negative`.

The `ForecastBackend` standard frame (`unique_id, ds, cutoff, model, y, yhat` + the same
quantile/interval columns) is the internal contract between adapters and everything downstream.

## Testing

```bash
make test                          # everything, from the repo root
uv run pytest pipelines/tests/forecasting
```

All tests use the synthetic generator and never touch the network (a fixture blocks
non-loopback sockets). They cover every node, the metric registry and fallback, leading-zero
trimming, `auto` resolution, the adapter contract and leakage checks (every backend, with and
without features), failure isolation, the M5 and Tourism mappings (on fake frames), daily →
monthly resampling, hierarchy aggregation (every aggregate equals the sum of its children,
grouped structures, feature roll-ups), reconciliation coherence for every method (with and
without non-negativity), method failure isolation, reconciliation backtests and method
selection, and full `KedroSession` runs: daily hierarchical with features, daily flat
univariate, and monthly hierarchical rolled up from daily data, including the MLflow run.

## Roadmap

Possible follow-ups: running backtests on several machines (series sharding, then a Ray/Spark
engine setting), an opt-in `top_k` refit at forecast time, pooled-residual conformal calibration,
reconciliation of every model (not only the champions) and temporal hierarchies.
