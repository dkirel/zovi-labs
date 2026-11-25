# 0002: Reconcile per-node champions, choose the method by backtest, mark one forecast to use

## Context

The forecasting pipeline forecasts every node of a hierarchy (e.g. total / state / store /
department / item for M5, or geography × purpose for Tourism Large). Forecasts made independently
per node don't add up across levels, and downstream planning needs coherent numbers. Several
reconciliation methods exist (BottomUp, TopDown, MinTrace variants). None is best on every
dataset, and sometimes the unreconciled forecasts are more accurate.

## Decision

- **Aggregate with `hierarchicalforecast.aggregate`** in ingestion (`forecasting/hierarchy.py`):
  every node at every level, the summing matrix and the level tags. Features roll up with their
  configured `agg`. Node ids are level values joined with `/`, so bottom ids equal the source ids.
  Constant columns such as `total` are prepended to every level for the call and stripped from
  the ids afterwards.
- **Base forecasts for every node with every model**, through the same backends; the per-series
  leaderboard picks a champion per node.
- **Reconcile the champions, not every model.** Each node contributes its own best base forecast
  and the reconciliation combines them. One forecast per node keeps the reconciliation step to one
  library call per method and window.
- **Choose the method by backtest.** In every backtest window the champions are reconciled with
  each configured method, scored with the same metric registry, and ranked per level and over all
  levels next to `none`. The best at `selection_level` is applied to the forecasts. Its
  in-sample residuals come from the backends' `fitted` values (in the protocol since PR 1).
- **One method per library call**, so a method that can't run (TopDown on a grouped hierarchy,
  MinTrace shrinkage without residuals) is logged and skipped.
- **Non-negative demand stays coherent.** With `output.clip_negative`, MinTrace is solved with
  non-negativity constraints instead of clipping afterwards, which would break coherence.
- **Contract: rows, not columns.** Base rows for every model (`reconciliation_method = none`) plus
  reconciled rows of each node's champion. `is_champion` marks exactly one row per series and
  timestamp, the forecast to use: reconciled when a method was selected, otherwise the base
  champion. Columns are unchanged, but `rank == 1` is no longer unique per series and
  timestamp, so the contract is bumped to **2.0** and `is_champion` is the only supported
  selector.
- **Like-for-like method comparison.** Methods are scored on the same windows: windows that
  couldn't be reconciled are dropped for `none` too, and a method that failed in any window is
  excluded from selection. In-sample residuals are restricted to timestamps every node shares
  (champions from mlforecast have no fitted values for their first lags).
- **Off by default.** `conf/base` keeps the hierarchy off (flat runs need no hierarchy metadata
  and skip the ~25% overhead); the make targets turn it on.
- **Resampling in ingestion**: daily data rolls up to monthly (target summed, features by
  `agg`), keeping only complete periods (except a launch period), so monthly runs and monthly
  hierarchies reuse the same pipeline.

## Consequences

- hierarchicalforecast is imported only by `hierarchy.py` and `reconciliation.py` (enforced by
  `tests/test_architecture.py`); metrics, selection and reporting stay library-free.
- Hierarchical runs keep in-sample fitted values for every model and window (needed only for the
  champions). That adds memory and some compute (CrostonOptimized fitted values are slow).
- The champion and the method are both selected on the same backtest windows, which slightly
  favours the selected combination. A held-out selection split would remove that bias at the cost
  of history.
- Ranking `all` levels averages every node's metric, so the bottom level (most nodes) dominates.
  Set `selection_level` to a specific level when that level matters most.
