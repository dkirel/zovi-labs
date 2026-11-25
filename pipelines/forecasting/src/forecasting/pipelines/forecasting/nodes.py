"""Refit on full history, forecast the horizon, and assemble the forecast contract."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from forecasting.columns import DS, HIER_LEVEL, ID, MODEL, YHAT, empty_failures, value_columns
from forecasting.config import RunConfig
from forecasting.models.base import empty_standard
from forecasting.models.registry import build_backends
from forecasting.schemas import contract_schema

logger = logging.getLogger(__name__)


def fit_and_forecast(
    history: pd.DataFrame, future_features: pd.DataFrame, parameters: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One ``forecast`` call per library; known-future features only when declared."""
    run = RunConfig.from_params(parameters)
    cols = [ID, DS, "y", *run.feature_names]
    x_future = future_features[[ID, DS, *run.feature_names]] if run.has_features else None
    frames, failures = [], []
    for backend in build_backends(run):
        frames.append(backend.forecast(history[cols], run.frequency.horizon, X_future=x_future))
        failures.append(backend.failures)
    preds = pd.concat(frames, ignore_index=True) if frames else empty_standard(run.output)
    fails = pd.concat([f for f in failures if not f.empty] or [empty_failures()], ignore_index=True)
    return preds, fails


def assemble_forecasts(
    raw_forecasts: pd.DataFrame,
    leaderboard: pd.DataFrame,
    history: pd.DataFrame,
    parameters: dict[str, Any],
) -> pd.DataFrame:
    """Join ranks, mark champions and write the forecast contract (validated with pandera).

    The champion is the best-ranked model that produced a forecast: if the backtest champion
    failed at forecast time, the next model is promoted (and logged). Models without a backtest
    rank are ranked after the ranked ones.
    """
    run = RunConfig.from_params(parameters)
    pairs = raw_forecasts[[ID, MODEL]].drop_duplicates()
    pairs = pairs.merge(leaderboard[[ID, MODEL, "rank"]], on=[ID, MODEL], how="left")
    pairs["_r"] = pairs["rank"].fillna(np.inf)
    pairs = pairs.sort_values([ID, "_r", MODEL], ignore_index=True)
    pairs["new_rank"] = pairs.groupby(ID).cumcount() + 1
    promoted = pairs[(pairs["new_rank"] == 1) & (pairs["rank"] != 1)]
    if len(promoted):
        logger.warning(
            "%d series: backtest champion has no forecast; promoted the next-best model: %s",
            len(promoted),
            promoted[[ID, MODEL]].head(10).to_dict("records"),
        )
    ranks = pairs[[ID, MODEL, "new_rank"]].rename(columns={"new_rank": "rank"})

    out = raw_forecasts.drop(columns=["cutoff", "y"]).merge(ranks, on=[ID, MODEL], how="left")
    out["rank"] = out["rank"].astype("int64")
    out["is_champion"] = out["rank"] == 1
    levels = history[[ID, HIER_LEVEL]].drop_duplicates()
    out = out.merge(levels, on=ID, how="left")
    out["reconciliation_method"] = "none"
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
        "reconciliation_method",
        "is_champion",
        "rank",
        YHAT,
        *value_columns(run.output),
        "forecast_origin",
        "frequency",
        "dataset",
        "contract_version",
    ]
    out = out[columns].sort_values([ID, MODEL, DS], ignore_index=True)
    return contract_schema(run.output).validate(out, lazy=True)
