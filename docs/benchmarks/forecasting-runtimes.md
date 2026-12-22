# Forecasting pipeline: runtime log

How long forecasting runs (`pipelines/`, `kedro run -p forecasting`) take, measured on real hardware. Use this as a
baseline to decide whether a change made the pipeline slower, how much a config change
will cost, and where to look when a run "takes too long". Add a row for every new run.

Wall-clock times. "Machine" matters a lot: the cloud session container has only 4 cores,
and every step uses all of them (`compute.n_jobs: -1`), so timings scale roughly with core
count.

## Machines

| Id | Description |
|---|---|
| `ccr-4c` | Claude Code cloud container: 4 vCPU, 15 GB RAM, Python 3.11, uv venv |
| `local-win-8c` | Windows workstation: 8 logical processors, 15.1 GB RAM, Python 3.11, uv venv |

## End-to-end runs (`kedro run -p forecasting`, all six stages)

| Date | Commit | Machine | Command | Series | Models | Wall time | Notes |
|---|---|---|---|---|---|---|---|
| 2026-11-22 | `c39ea47` | (PR author's env) | `make forecast-daily` | 24 synthetic | 7 | ~2 min | from PR #3 description, features on |
| 2026-11-22 | `c39ea47` | (PR author's env) | `make forecast-daily USE_FEATURES=false` | 24 synthetic | 7 | ~1.6 min | from PR #3 description |
| 2026-11-22 | `0fd2dbc` | `ccr-4c` | `make forecast-m5` | 100 M5 FOODS | 7 | **23 min 54 s** | user 81m38s: all 4 cores busy. 0 failures |
| 2026-11-22 | `0fd2dbc` | `ccr-4c` | `make forecast-m5 USE_FEATURES=false` | 100 M5 FOODS | 7 | **13 min 2 s** | user 44m12s. statsforecast backtest 8m50s, forecast 3m6s, load 50s. 0 failures. Champion MASE 0.740 vs 0.738 with features |
| 2026-11-23 | `52dbb44` | `ccr-4c` | `make forecast-m5` | 100 M5 FOODS | 7 | **5 min 25 s** | user 14m39s. Reduced AutoARIMA search, conformal_windows 10. Includes the first M5 download (~20 s). 0 failures. Champion MASE 0.738 |
| 2026-11-23 | `52dbb44` | `ccr-4c` | `make forecast-m5 USE_FEATURES=false SKIP_PREP=true` | 100 M5 FOODS | 7 | **1 min 57 s** | user 6m13s. No data preparation. 0 failures. Champion MASE 0.740 |
| 2026-11-23 | `6da5b9d` | `ccr-4c` | `make forecast-m5 SKIP_PREP=true` | 100 M5 FOODS | 7 | **4 min 11 s** | user 13m36s. ARIMA noise warnings filtered: log 73k → 424 lines |
| 2026-11-25 | `dcd4611` | `ccr-4c` | `make forecast-daily` | 24 synthetic → 39 nodes (hierarchy) | 7 | **1 min 3 s** | user 2m48s. Backtests 34 s, forecast 11 s. Selected MinTraceOLS (MASE 0.707 vs 0.711 unreconciled) |
| 2026-11-25 | `dcd4611` | `ccr-4c` | `make forecast-monthly` | 24 synthetic daily → monthly, 39 nodes | 4 | **29 s** | user 1m5s. Selected MinTraceShrink: MASE 0.711 vs 0.755 (+5.8%; +12–20% on aggregate levels) |
| 2026-11-25 | `dcd4611` | `ccr-4c` | `make forecast-tourism` | 304 Tourism Large → 555 nodes (grouped) | 4 | **4 min 47 s** | user 13m28s. First download included. Backtests 186 s, forecast 61 s, reconciliation backtests 18 s. TopDown skipped (grouped hierarchy). Selected none (MASE 0.850); MinTrace better on 7 of 8 levels by 1–3% but worse at the bottom |
| 2026-11-25 | `dcd4611` | `ccr-4c` | `make forecast-m5 SKIP_PREP=true` | 100 M5 FOODS → 116 nodes (hierarchy) | 7 | **5 min 9 s** | user 14m24s (flat: 4 min 11 s). Backtests 223 s (with fitted values), forecast 57 s, reconciliation backtests 9 s. 0 failures. Selected none (MASE 0.741); MinTraceOLS +0.5–4.7% on aggregate levels |
| 2026-11-25 | `dcd4611` | `ccr-4c` | `make forecast-m5 FREQUENCY=monthly USE_FEATURES=false` | M5 daily → monthly: 88 of 100 series (12 short of 60 months) → 104 nodes | 4 | **1 min 12 s** | user 2m16s. Includes loading the full daily history. Selected BottomUp: MASE 0.872 vs 0.879 (+10.4% at total) |
| 2026-11-25 | `710283f` | `ccr-4c` | `make forecast-daily` | 24 synthetic → 39 nodes | 7 | **1 min 2 s** | After review fixes (like-for-like method comparison, balanced residuals, zero end padding). Same selection (MinTraceOLS 0.707 vs 0.711) |
| 2026-11-25 | `710283f` | `ccr-4c` | `make forecast-monthly` | 39 nodes | 4 | **29 s** | MinTraceShrink 0.710 vs 0.755 (0.711 before balanced residuals) |
| 2026-11-25 | `710283f` | `ccr-4c` | `make forecast-tourism SKIP_PREP=true` | 555 nodes | 4 | **3 min 56 s** | No download/prep. Same selection (none, 0.850) |
| 2026-11-25 | `710283f` | `ccr-4c` | `make forecast-m5` | 116 nodes | 7 | **5 min 26 s** | user 15m22s, includes prep into the new `data/01_raw/m5/daily/`. Same selection (none, 0.741). 0 failures |
| 2026-11-25 | `710283f` | `ccr-4c` | `make forecast-m5 FREQUENCY=monthly USE_FEATURES=false` | 104 nodes | 4 | **1 min 27 s** | Includes prep into `data/01_raw/m5/monthly/`. BottomUp 0.872 vs 0.879 |
| 2026-11-25 | `710283f` | `ccr-4c` | `make forecast-m5 SKIP_PREP=true` (after the monthly run) | 116 nodes | 7 | **4 min 37 s** | Reuses the daily raw frames; before raw partitioning by frequency this failed after a monthly run |
| 2026-12-21 | `628c453` | `local-win-8c` | `kedro run -p forecasting --params "dataset=synthetic,frequency=daily,use_features=true,hierarchy.enabled=true"` | 24 synthetic → 39 nodes | 7 | **94.2 s** | Full run, features and hierarchy enabled; MinTraceOLS selected |
| 2026-12-21 | working tree | `local-win-8c` | `kedro run -p forecasting --params "dataset=food_demand,frequency=weekly,use_features=true,datasets.food_demand.n_centers=2,datasets.food_demand.n_meals=2,hierarchy.enabled=true,compute.n_jobs=1"` | 4 bottom series → 8 nodes | 4 | **21.7 s** | Kaggle Food Demand; 2 centers × 2 meals, 10-week holdout; MinTraceShrink selected (MASE 0.427) |
| 2026-12-21 | working tree | `local-win-8c` | same Food Demand subset (includes backtest comparison plots) | 4 bottom series → 8 nodes | 4 | **44.4 s** | Rerun after adding historical actual-vs-forecast charts; MinTraceShrink selected (MASE 0.427) |
| 2026-12-21 | review-fixes working tree | `local-win-8c` | `kedro run -p forecasting --params "dataset=food_demand,frequency=weekly,use_features=true,hierarchy.enabled=true"` | 100 bottom series → 113 nodes | 4 | **95.8 s** | Default 10×10 Kaggle subset; cached CSVs; run succeeded, BottomUp selected (MASE 0.543, +0.9% vs none) |

### Per-node breakdown: `make forecast-m5` (features), `52dbb44`, `ccr-4c`

After the M5 review fixes (reduced AutoARIMA order search, `conformal_windows: 10`):

| Node | With features | Univariate | Before (`0fd2dbc`, features) |
|---|---|---|---|
| `load_source` (download + M5 CSVs + subset) | 73 s | skipped (`SKIP_PREP`) | ~70 s |
| `run_backtests`, statsforecast | **2 min 49 s** | 68 s | 16 min 37 s |
| `run_backtests`, mlforecast | 13 s | 11 s | ~8 s |
| `fit_and_forecast` | 56 s | 24 s | 5 min 45 s |
| everything else | ~15 s | ~10 s | ~15 s |

LightGBM got slightly slower because conformal calibration now trains `1 + 10` times per fit
instead of `1 + 2`.

Conformal coverage on this run (leaderboard medians, 80% / 95% targets):

| Model | `0fd2dbc` (cw=2) | `52dbb44` (cw=10) |
|---|---|---|
| lgbm_global | 0.62 / 0.68 | 0.81 / 0.92 |
| croston_tsb | 0.62 / 0.68 | 0.79 / 0.92 |
| croston | 0.63 / 0.68 | 0.82 / 0.92 |
| auto_ets, auto_arima (native) | 0.90 / 0.98, 0.88 / 0.98 | unchanged |

Champions with features: auto_ets 41, lgbm_global 32, croston_tsb 9, naive 8, auto_arima 6,
croston 2, seasonal_naive 2.

### Per-node breakdown: `make forecast-m5` (features), `0fd2dbc`, `ccr-4c`

| Node | Time | Share |
|---|---|---|
| `load_source` (M5 CSVs from local cache, subset) | ~70 s | 5% |
| ingestion + diagnostics | ~5 s | <1% |
| `run_backtests`, statsforecast (6 models) | **16 min 37 s** | 70% |
| `run_backtests`, mlforecast (LightGBM) | ~8 s | <1% |
| `fit_and_forecast` (all 7 models refit) | 5 min 45 s | 24% |
| metrics, leaderboard, reporting, plots | ~10 s | <1% |

Data: 100 series × ~870 days (2014-01-01 → 2016-05-20), horizon 30, 3 backtest windows,
step 30, conformal_windows 2, features `sell_price, snap, event_flag`.

The log was ~18.5k lines, ~2,000 of them `SingularMatrixWarning` from AutoARIMA with exog
(82/100 series have a constant `sell_price` over the last 120 days).

## Per-model backtest timings

One model at a time, `cross_validate` only (h=30, 3 windows, step 30, levels 80/95),
first 25 M5 series, `0fd2dbc`, `ccr-4c`:

| Model | Univariate | With features |
|---|---|---|
| naive / seasonal_naive / croston / croston_tsb | 0.2 s each | 0.2 s each |
| auto_ets | 3.8 s | 3.8 s |
| lgbm_global | 4.3 s | 4.6 s |
| **auto_arima** | **117.9 s** | **228.6 s** |

AutoARIMA is ~95% of the statsforecast time; exog roughly doubles it. It is champion for only
10–12 of 100 M5 series.

AutoARIMA settings (25 series, univariate, same backtest; MASE is an approximate relative
comparison, scaled on full history):

| Setting | Time | MASE |
|---|---|---|
| default (`stepwise`, max_p/q=5, max_P/Q=2) | 117.4 s | 0.698 |
| `approximation: true` | 57.6 s | 0.710 |
| `max_p: 2, max_q: 2, max_P: 1, max_Q: 1` | 30.1 s | 0.707 |
| both | 12.1 s | 0.712 |

## Other measurements

| Date | What | Result |
|---|---|---|
| 2026-11-22 | TSB conformal coverage vs `conformal_windows` (40 M5 series, h=30, 3 windows) | cw=2: 63%/69% (80/95 target); cw=5: 75%/85%; cw=10: 79%/91%; cw=20: 81%/93% |

## Data access notes

- `datasetsforecast` downloads M5 from `github.com/Nixtla/m5-forecasts/raw/...`, which the
  cloud proxy refused (403) even with github.com allowed. The same file works from
  `https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip`. Unzip it into
  `pipelines/data/01_raw/m5/m5/datasets/` and the loader uses the cache.

### Hierarchy overhead (PR 2, `dcd4611`, `ccr-4c`)

On M5 daily, enabling the hierarchy adds 16 aggregate nodes (+16%) and keeps in-sample fitted
values for every model and window (needed for MinTrace shrinkage and bootstrap intervals). The
run went from 4 min 11 s to 5 min 9 s (`SKIP_PREP`). Reconciliation itself is cheap: every
method over 3 backtest windows took 9 s on M5 and 18 s on Tourism (555 nodes, about 2 s per
method and window). CrostonOptimized fitted values are documented as "very expensive" by
statsforecast, but they did not show up as a bottleneck at this size.
