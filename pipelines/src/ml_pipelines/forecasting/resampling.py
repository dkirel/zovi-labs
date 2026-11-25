"""Resample long frames to a coarser frequency (e.g. daily -> monthly), vectorized.

Periods are labelled by their start (``closed="left", label="left"``), which matches anchored
start frequencies such as ``MS`` and ``W-MON``. A period is *complete* when every source period
inside it is present (and, for features, non-null).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

from ml_pipelines.forecasting.columns import DS, ID

logger = logging.getLogger(__name__)


def _grouper(freq: str) -> pd.Grouper:
    return pd.Grouper(key=DS, freq=freq, closed="left", label="left")


def expected_counts(start: pd.Timestamp, end: pd.Timestamp, source: str, target: str) -> pd.Series:
    """Number of source periods in each full target period overlapping ``[start, end]``."""
    offset = to_offset(target)
    first = offset.rollback(start)  # pyright: ignore[reportAttributeAccessIssue]
    stop = offset.rollback(end) + offset  # pyright: ignore[reportAttributeAccessIssue]
    grid = pd.date_range(first, stop, freq=source, inclusive="left")
    counts = pd.Series(1, index=grid).resample(target, closed="left", label="left").count()
    if len(counts) >= len(grid) or (counts == 0).any():
        raise ValueError(
            f"cannot resample {source!r} to {target!r}: the target frequency must be coarser"
        )
    return counts


def resample_frame(
    frame: pd.DataFrame,
    aggs: dict[str, str],
    source: str,
    target: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate ``aggs`` columns per ``(unique_id, period)``.

    Returns the resampled frame and, per row, the number of non-null source values of each
    column relative to the expected count (``<col>__complete`` booleans) plus ``__rows_complete``
    (every source period present). Callers decide what to do with incomplete periods.
    """
    if frame.empty:
        empty = frame[[ID, DS, *aggs]].iloc[0:0]
        return empty, empty.assign(__rows_complete=pd.Series(dtype=bool))
    expected = expected_counts(frame[DS].min(), frame[DS].max(), source, target)
    grouped = frame.groupby([ID, _grouper(target)], sort=True)
    values = grouped.agg(
        **{c: pd.NamedAgg(column=c, aggfunc=a) for c, a in aggs.items()}  # pyright: ignore[reportArgumentType]
    )
    counts = grouped[list(aggs)].count()
    rows = grouped.size()
    out = values.reset_index()
    exp = out[DS].map(expected).to_numpy()
    flags = pd.DataFrame({ID: out[ID], DS: out[DS]})
    flags["__rows_complete"] = rows.to_numpy() >= exp
    for c in aggs:
        flags[f"{c}__complete"] = counts[c].to_numpy() >= exp
        flags[f"{c}__any"] = counts[c].to_numpy() > 0
    return out, flags


def resample_history(
    history: pd.DataFrame, target_col: str, feature_aggs: dict[str, str], source: str, target: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resample the (gap-filled) history: target summed, features by their ``agg``.

    Incomplete periods are dropped, except the first period of a series that started after the
    data window began (a mid-period launch after trimming leading zeros): its partial total is
    real demand. A trailing partial period (the data ends mid-period) is always dropped.
    Returns the resampled history and a per-series report of dropped partial periods.
    """
    aggs = {target_col: "sum", **feature_aggs}
    values = history[[ID, DS, *aggs]]
    out, flags = resample_frame(values, aggs, source, target)
    # sum of an all-NaN period (gap_fill target: nan) stays NaN rather than 0
    out[target_col] = np.where(flags[f"{target_col}__any"], out[target_col], np.nan)
    first_seen = history.groupby(ID)[DS].min()
    window_start = history[DS].min()
    is_first = out.groupby(ID).cumcount() == 0
    launched_late = out[ID].map(first_seen).to_numpy() > window_start
    is_last = out.groupby(ID).cumcount(ascending=False) == 0
    complete = flags["__rows_complete"].to_numpy()
    keep = complete | (is_first.to_numpy() & launched_late & ~is_last.to_numpy())
    dropped = (
        pd.Series(~keep, index=out.index)
        .groupby(out[ID])
        .sum()
        .astype("int64")
        .rename("partial_periods_dropped")
        .rename_axis(ID)
        .reset_index()
    )
    n = int(dropped["partial_periods_dropped"].sum())
    if n:
        logger.info(
            "Resampling %s -> %s: dropped %d incomplete period(s) at the edges of %d series",
            source,
            target,
            n,
            int((dropped["partial_periods_dropped"] > 0).sum()),
        )
    return out[keep].reset_index(drop=True), dropped


def resample_features(
    features: pd.DataFrame, feature_aggs: dict[str, str], source: str, target: str
) -> pd.DataFrame:
    """Resample known-future features (history and horizon). Values of periods with missing
    source values are set to NaN, so an incomplete horizon fails the future-features check."""
    if not feature_aggs:
        return features[[ID, DS]].iloc[0:0].reset_index(drop=True)
    out, flags = resample_frame(features[[ID, DS, *feature_aggs]], feature_aggs, source, target)
    for c in feature_aggs:
        out[c] = np.where(flags[f"{c}__complete"].to_numpy(), out[c], np.nan)
    return out
