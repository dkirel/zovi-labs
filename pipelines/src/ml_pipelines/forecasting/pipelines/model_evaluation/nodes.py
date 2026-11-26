"""Rolling-origin backtests, metrics per window, and leaderboards per series and per
hierarchy level × reconciliation method."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from ml_pipelines.forecasting.columns import (
    CUTOFF,
    DS,
    HIER_LEVEL,
    ID,
    MODEL,
    RECONCILIATION_METHOD,
    YHAT,
    Y,
    empty_failures,
    value_columns,
)
from ml_pipelines.forecasting.config import NO_RECONCILIATION, RunConfig
from ml_pipelines.forecasting.hierarchy import tags_dict
from ml_pipelines.forecasting.metrics.registry import (
    MetricContext,
    compute_metric_table,
    seasonal_naive_scale,
)
from ml_pipelines.forecasting.models.base import empty_fitted, empty_standard
from ml_pipelines.forecasting.models.registry import build_backends
from ml_pipelines.forecasting.reconciliation import reconcile_champions
from ml_pipelines.forecasting.selection import (
    champion_frames,
    rank_reconciliation_methods,
    select_champions,
)

logger = logging.getLogger(__name__)

RECONCILIATION_FAILURE_COLUMNS = [CUTOFF, RECONCILIATION_METHOD, "error"]


def split_exog(history: pd.DataFrame, run: RunConfig) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Target frame and (only when features are used) the exogenous frame."""
    target = history[[ID, DS, Y]]
    if not run.has_features:
        return target, None
    return target, history[[ID, DS, *run.feature_names]]


def run_backtests(
    history: pd.DataFrame, parameters: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One ``cross_validate`` call per library over all series (every node) and models.

    With the hierarchy enabled the in-sample fitted values of every window are kept too: MinTrace
    shrinkage and bootstrap intervals need the champions' residuals.
    """
    run = RunConfig.from_params(parameters)
    target, exog = split_exog(history, run)
    bt = run.frequency.backtest
    keep_fitted = run.hierarchy.enabled
    frames, failures, fitted = [], [], []
    for backend in build_backends(run):
        logger.info(
            "Backtesting %s models %s (h=%d, windows=%d, step=%d, exog=%s, series=%d)",
            backend.name,
            [s.name for s in run.active_models if s.backend == backend.name],
            run.frequency.horizon,
            bt.n_windows,
            bt.step_size,
            exog is not None,
            target[ID].nunique(),
        )
        frames.append(
            backend.cross_validate(
                target,
                run.frequency.horizon,
                bt.n_windows,
                X=exog,
                step_size=bt.step_size,
                fitted=keep_fitted,
            )
        )
        failures.append(backend.failures)
        if keep_fitted:
            fitted.append(backend.fitted_values())
    preds = pd.concat(frames, ignore_index=True) if frames else empty_standard(run.output)
    fails = pd.concat([f for f in failures if not f.empty] or [empty_failures()], ignore_index=True)
    fits = [f for f in fitted if not f.empty]
    fitted_out = pd.concat(fits, ignore_index=True) if fits else empty_fitted()
    levels = history[[ID, HIER_LEVEL]].drop_duplicates()
    preds = preds.merge(levels, on=ID, how="left")
    return preds, fails, fitted_out


def compute_metrics(
    backtest_forecasts: pd.DataFrame, history: pd.DataFrame, parameters: dict[str, Any]
) -> pd.DataFrame:
    """Every enabled metric per series × model × window."""
    run = RunConfig.from_params(parameters)
    scale = seasonal_naive_scale(history, backtest_forecasts, run.frequency.season_length)
    ctx = MetricContext(output=run.output, scale=scale)
    table = compute_metric_table(backtest_forecasts, run.metrics.enabled, ctx)
    table["window"] = table.groupby([ID, MODEL])[CUTOFF].rank(method="dense").astype("int64")
    levels = backtest_forecasts[[ID, HIER_LEVEL]].drop_duplicates()
    table = levels.merge(table, on=ID)
    front = [ID, HIER_LEVEL, MODEL, CUTOFF, "window"]
    return table[front + [c for c in table.columns if c not in front]].sort_values(
        [ID, MODEL, CUTOFF], ignore_index=True
    )


def build_leaderboard(metrics_by_window: pd.DataFrame, parameters: dict[str, Any]) -> pd.DataFrame:
    """Average metrics over windows and rank models per series (champion = rank 1)."""
    run = RunConfig.from_params(parameters)
    board = select_champions(
        metrics_by_window.drop(columns=["window"]), run.metrics.primary, run.metrics.tie_breaker
    )
    champs = board.loc[board["is_champion"], MODEL].value_counts()
    logger.info("Champions by model: %s", champs.to_dict())
    return board


# ----------------------------------------------------------------------------- reconciliation
def empty_reconciled_backtests(run: RunConfig) -> pd.DataFrame:
    frame = empty_standard(run.output)
    frame[RECONCILIATION_METHOD] = pd.Series(dtype=str)
    frame[HIER_LEVEL] = pd.Series(dtype=str)
    return frame[reconciled_columns(run)]


def reconciled_columns(run: RunConfig) -> list[str]:
    return [ID, DS, CUTOFF, HIER_LEVEL, MODEL, RECONCILIATION_METHOD, Y, YHAT] + value_columns(
        run.output
    )


def reconcile_backtests(
    backtest_forecasts: pd.DataFrame,
    backtest_fitted: pd.DataFrame,
    leaderboard: pd.DataFrame,
    summing_matrix: pd.DataFrame,
    hierarchy_tags: pd.DataFrame,
    parameters: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconcile each window's champion forecasts with every configured method.

    Returns one row per node × step × window × method, including ``none`` (the unreconciled
    champions) for comparison, and the method failures. Empty when the hierarchy is disabled.
    A window where some node has no champion forecast is not reconciled (logged).
    """
    run = RunConfig.from_params(parameters)
    fails_empty = pd.DataFrame({c: pd.Series(dtype=str) for c in RECONCILIATION_FAILURE_COLUMNS})
    if not run.hierarchy.enabled:
        return empty_reconciled_backtests(run), fails_empty
    fc, fit = champion_frames(backtest_forecasts, backtest_fitted, leaderboard)
    tags = tags_dict(hierarchy_tags)
    nodes = set(summing_matrix[ID])
    base = fc.assign(**{RECONCILIATION_METHOD: NO_RECONCILIATION})
    parts, failures = [base[reconciled_columns(run)]], []
    for cutoff, window in fc.groupby(CUTOFF, sort=True):  # one call per window (n_windows)
        missing = nodes - set(window[ID])
        if missing:
            logger.warning(
                "Window %s: %d node(s) have no champion forecast (e.g. %s); not reconciled",
                cutoff,
                len(missing),
                sorted(missing)[:3],
            )
            failures.append(
                {CUTOFF: str(cutoff), RECONCILIATION_METHOD: "all", "error": "missing nodes"}
            )
            continue
        window_fit = fit[fit[CUTOFF] == cutoff] if not fit.empty else None
        rec, fails = reconcile_champions(
            window, window_fit, summing_matrix, tags, run.hierarchy, run.output
        )
        failures += [{CUTOFF: str(cutoff), **f} for f in fails]
        keys = window[[ID, DS, CUTOFF, HIER_LEVEL, MODEL, Y]]
        parts.append(rec.merge(keys, on=[ID, DS], how="left")[reconciled_columns(run)])
    out = pd.concat(parts, ignore_index=True).sort_values(
        [ID, RECONCILIATION_METHOD, CUTOFF, DS], ignore_index=True
    )
    fails = (
        pd.DataFrame(failures, columns=RECONCILIATION_FAILURE_COLUMNS) if failures else fails_empty
    )
    logger.info(
        "Reconciliation backtests: methods %s over %d window(s)",
        sorted(out[RECONCILIATION_METHOD].unique()),
        out[CUTOFF].nunique(),
    )
    return out, fails


def compute_reconciliation_metrics(
    reconciled_backtests: pd.DataFrame, history: pd.DataFrame, parameters: dict[str, Any]
) -> pd.DataFrame:
    """Every enabled metric per node × reconciliation method × window."""
    run = RunConfig.from_params(parameters)
    front = [ID, HIER_LEVEL, RECONCILIATION_METHOD, CUTOFF, "window"]
    if reconciled_backtests.empty:
        cols = {c: pd.Series(dtype=str) for c in (ID, HIER_LEVEL, RECONCILIATION_METHOD)}
        frame = pd.DataFrame(cols)
        frame[CUTOFF] = pd.Series(dtype="datetime64[ns]")
        frame["window"] = pd.Series(dtype="int64")
        for m in run.metrics.enabled:
            frame[m] = pd.Series(dtype=float)
        return frame
    as_models = reconciled_backtests.drop(columns=[MODEL]).rename(
        columns={RECONCILIATION_METHOD: MODEL}
    )
    table = compute_metrics(as_models, history, parameters).rename(
        columns={MODEL: RECONCILIATION_METHOD}
    )
    return table[front + [c for c in table.columns if c not in front]]


def comparable_windows(metrics: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Keep only what can be compared like for like.

    The windows are those that were reconciled (a window skipped because a node had no champion
    forecast is dropped for ``none`` too). A method missing any of those windows (it failed
    there) is excluded from selection rather than averaged over fewer windows. Returns the
    filtered metrics and the excluded methods.
    """
    method = metrics[RECONCILIATION_METHOD]
    reconciled = metrics.loc[method != NO_RECONCILIATION, CUTOFF]
    windows = set(reconciled)
    if not windows:
        return metrics.iloc[0:0], []
    have = metrics.groupby(RECONCILIATION_METHOD)[CUTOFF].agg(lambda c: set(c) & windows)
    excluded = sorted(str(m) for m, w in have.items() if w != windows)
    keep = metrics[CUTOFF].isin(windows) & ~method.isin(excluded)
    return metrics[keep], excluded


def build_reconciliation_leaderboard(
    reconciliation_metrics: pd.DataFrame, parameters: dict[str, Any]
) -> pd.DataFrame:
    """Methods (and ``none``) ranked per hierarchy level and over ``all`` levels; the best method
    at ``hierarchy.selection_level`` is selected for the forecasts."""
    run = RunConfig.from_params(parameters)
    if reconciliation_metrics.empty:
        return pd.DataFrame(
            {
                HIER_LEVEL: pd.Series(dtype=str),
                RECONCILIATION_METHOD: pd.Series(dtype=str),
                "rank": pd.Series(dtype="int64"),
                "is_best": pd.Series(dtype=bool),
                "is_selected": pd.Series(dtype=bool),
                "gain_vs_none": pd.Series(dtype=float),
            }
        )
    comparable, excluded = comparable_windows(reconciliation_metrics)
    if excluded:
        logger.warning(
            "Reconciliation methods %s failed in some backtest windows and are excluded from "
            "selection (see reconciliation_failures)",
            excluded,
        )
    if comparable.empty:
        logger.warning("No backtest window was reconciled; forecasts stay unreconciled")
        return build_reconciliation_leaderboard(comparable, parameters)
    board = rank_reconciliation_methods(
        comparable,
        run.metrics.primary,
        run.metrics.tie_breaker,
        run.hierarchy.selection_level,
    )
    selected = board.loc[board["is_selected"]]
    if len(selected):
        row = selected.iloc[0]
        logger.info(
            "Selected reconciliation method at level %r: %s (%s %.4f, gain vs none %+.1f%%)",
            run.hierarchy.selection_level,
            row[RECONCILIATION_METHOD],
            row["selection_metric"],
            row["selection_score"],
            100 * float(row["gain_vs_none"]) if pd.notna(row["gain_vs_none"]) else float("nan"),
        )
    return board
