"""Refit on full history, forecast the horizon, reconcile, and assemble the forecast contract."""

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
from ml_pipelines.forecasting.models.base import empty_fitted, empty_standard
from ml_pipelines.forecasting.models.registry import build_backends
from ml_pipelines.forecasting.reconciliation import reconcile_champions
from ml_pipelines.forecasting.schemas import contract_schema
from ml_pipelines.forecasting.selection import champion_frames, rank_available, selected_method

logger = logging.getLogger(__name__)


def fit_and_forecast(
    history: pd.DataFrame, future_features: pd.DataFrame, parameters: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One ``forecast`` call per library; known-future features only when declared.

    With the hierarchy enabled the in-sample fitted values are kept for reconciliation.
    """
    run = RunConfig.from_params(parameters)
    cols = [ID, DS, Y, *run.feature_names]
    x_future = future_features[[ID, DS, *run.feature_names]] if run.has_features else None
    keep_fitted = run.hierarchy.enabled
    frames, failures, fitted = [], [], []
    for backend in build_backends(run):
        frames.append(
            backend.forecast(
                history[cols], run.frequency.horizon, X_future=x_future, fitted=keep_fitted
            )
        )
        failures.append(backend.failures)
        if keep_fitted:
            fitted.append(backend.fitted_values())
    preds = pd.concat(frames, ignore_index=True) if frames else empty_standard(run.output)
    fails = pd.concat([f for f in failures if not f.empty] or [empty_failures()], ignore_index=True)
    fits = [f for f in fitted if not f.empty]
    return preds, fails, pd.concat(fits, ignore_index=True) if fits else empty_fitted()


def _empty_reconciled_forecasts(run: RunConfig) -> pd.DataFrame:
    frame = empty_standard(run.output).drop(columns=[CUTOFF, Y])
    frame[RECONCILIATION_METHOD] = pd.Series(dtype=str)
    return frame[[ID, DS, MODEL, RECONCILIATION_METHOD, YHAT, *value_columns(run.output)]]


def reconcile_forecasts(
    raw_forecasts: pd.DataFrame,
    forecast_fitted: pd.DataFrame,
    leaderboard: pd.DataFrame,
    reconciliation_leaderboard: pd.DataFrame,
    summing_matrix: pd.DataFrame,
    hierarchy_tags: pd.DataFrame,
    parameters: dict[str, Any],
) -> pd.DataFrame:
    """Reconcile each node's champion forecast with the method selected in the backtests.

    Empty when the hierarchy is disabled, ``none`` was selected, some node has no forecast, or
    the method fails at forecast time (logged); the contract then carries base forecasts only.
    ``model`` holds each node's champion (the base forecast that was reconciled).
    """
    run = RunConfig.from_params(parameters)
    empty = _empty_reconciled_forecasts(run)
    method = selected_method(reconciliation_leaderboard)
    if not run.hierarchy.enabled or method == NO_RECONCILIATION:
        logger.info("No reconciliation for the forecasts (selected: %s)", method)
        return empty
    fc, fit = champion_frames(raw_forecasts, forecast_fitted, leaderboard)
    missing = set(summing_matrix[ID]) - set(fc[ID])
    if missing:
        logger.warning(
            "%d node(s) have no forecast (e.g. %s); forecasts are not reconciled",
            len(missing),
            sorted(missing)[:3],
        )
        return empty
    rec, fails = reconcile_champions(
        fc,
        fit if not fit.empty else None,
        summing_matrix,
        tags_dict(hierarchy_tags),
        run.hierarchy,
        run.output,
        methods=[method],
    )
    if fails:
        logger.warning("Selected method %s failed at forecast time: %s", method, fails[0]["error"])
        return empty
    out = rec.merge(fc[[ID, MODEL]].drop_duplicates(), on=ID, how="left")
    logger.info("Reconciled %d nodes with %s", out[ID].nunique(), method)
    return out[empty.columns]


def assemble_forecasts(
    raw_forecasts: pd.DataFrame,
    reconciled_forecasts: pd.DataFrame,
    leaderboard: pd.DataFrame,
    history: pd.DataFrame,
    parameters: dict[str, Any],
) -> pd.DataFrame:
    """Join ranks, mark the forecast to use, and write the forecast contract (pandera-validated).

    Base forecasts of every model are kept (``reconciliation_method = "none"``), ranked by the
    backtest; if the backtest champion failed at forecast time the next model is promoted
    (logged). Reconciled rows (the selected method applied to each node's champion) carry the
    champion's model name and rank 1. ``is_champion`` marks exactly one row per series and
    timestamp: the reconciled forecast when there is one, otherwise the base champion.
    """
    run = RunConfig.from_params(parameters)
    ranks = rank_available(raw_forecasts[[ID, MODEL]], leaderboard)
    promoted = ranks[(ranks["rank"] == 1) & (ranks["backtest_rank"] != 1)]
    if len(promoted):
        logger.warning(
            "%d series: backtest champion has no forecast; promoted the next-best model: %s",
            len(promoted),
            promoted[[ID, MODEL]].head(10).to_dict("records"),
        )
    base = raw_forecasts.drop(columns=[CUTOFF, Y]).merge(
        ranks[[ID, MODEL, "rank"]], on=[ID, MODEL], how="left"
    )
    base[RECONCILIATION_METHOD] = NO_RECONCILIATION
    base["is_champion"] = base["rank"] == 1
    if not reconciled_forecasts.empty:
        rec = reconciled_forecasts.assign(rank=1, is_champion=True)
        reconciled_ids = set(rec[ID])
        base.loc[base[ID].isin(reconciled_ids), "is_champion"] = False
        out = pd.concat([base, rec[base.columns]], ignore_index=True)
    else:
        out = base
    out["rank"] = out["rank"].astype("int64")
    out["is_champion"] = out["is_champion"].astype(bool)
    levels = history[[ID, HIER_LEVEL]].drop_duplicates()
    out = out.merge(levels, on=ID, how="left")
    origin = history.groupby(ID)[DS].max().rename("forecast_origin")
    out = out.merge(origin, left_on=ID, right_index=True, how="left")
    out["forecast_origin"] = out["forecast_origin"].astype("datetime64[ns]")
    out["frequency"] = run.frequency.name
    out["dataset"] = run.dataset
    out["contract_version"] = run.output.contract_version

    columns = [
        ID,
        DS,
        HIER_LEVEL,
        MODEL,
        RECONCILIATION_METHOD,
        "is_champion",
        "rank",
        YHAT,
        *value_columns(run.output),
        "forecast_origin",
        "frequency",
        "dataset",
        "contract_version",
    ]
    out = out[columns].sort_values([ID, MODEL, RECONCILIATION_METHOD, DS], ignore_index=True)
    return contract_schema(run.output).validate(out, lazy=True)
