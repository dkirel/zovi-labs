# Forecasting pipeline: runtime log

How long `pipelines/forecasting` runs take, measured on real hardware. Use this as a
baseline to decide whether a change made the pipeline slower, how much a config change
will cost, and where to look when a run "takes too long". Add a row for every new run.

Wall-clock times. "Machine" matters a lot: the cloud session container has only 4 cores,
and every step uses all of them (`compute.n_jobs: -1`), so timings scale roughly with core
count.

## Machines

| Id | Description |
|---|---|
| `ccr-4c` | Claude Code cloud container: 4 vCPU, 15 GB RAM, Python 3.11, uv venv |

## End-to-end runs (`kedro run`, all six pipelines)

| Date | Commit | Machine | Command | Series | Models | Wall time | Notes |
|---|---|---|---|---|---|---|---|
| 2026-11-22 | `c39ea47` | (PR author's env) | `make forecast-daily` | 24 synthetic | 7 | ~2 min | from PR #3 description, features on |
| 2026-11-22 | `c39ea47` | (PR author's env) | `make forecast-daily USE_FEATURES=false` | 24 synthetic | 7 | ~1.6 min | from PR #3 description |
| 2026-11-22 | `0fd2dbc` | `ccr-4c` | `make forecast-m5` | 100 M5 FOODS | 7 | **23 min 54 s** | user 81m38s: all 4 cores busy. 0 failures |
| 2026-11-22 | `0fd2dbc` | `ccr-4c` | `make forecast-m5 USE_FEATURES=false` | 100 M5 FOODS | 7 | _running_ | |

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

_(to be filled from `prof.py`-style runs: one model at a time, `cross_validate` only)_

## Other measurements

| Date | What | Result |
|---|---|---|
| 2026-11-22 | TSB conformal coverage vs `conformal_windows` (40 M5 series, h=30, 3 windows) | cw=2: 63%/69% (80/95 target); cw=5: 75%/85%; cw=10: 79%/91%; cw=20: 81%/93% |

## Data access notes

- `datasetsforecast` downloads M5 from `github.com/Nixtla/m5-forecasts/raw/...`, which the
  cloud proxy refused (403) even with github.com allowed. The same file works from
  `https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip`. Unzip it into
  `pipelines/forecasting/data/01_raw/m5/m5/datasets/` and the loader uses the cache.
