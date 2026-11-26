"""Validate, trim, gap-fill, resample and window the history; build the future-features frame."""

from __future__ import annotations

import logging
from typing import Any, cast

import pandas as pd
from utilsforecast.preprocessing import fill_gaps as uf_fill_gaps
from utilsforecast.processing import make_future_dataframe

from ml_pipelines.forecasting.columns import BOTTOM_LEVEL, DS, HIER_LEVEL, ID, Y
from ml_pipelines.forecasting.config import GapFillStrategy, RunConfig
from ml_pipelines.forecasting.hierarchy import aggregate_hierarchy
from ml_pipelines.forecasting.resampling import resample_features, resample_history
from ml_pipelines.forecasting.schemas import input_schema

logger = logging.getLogger(__name__)

KEYS = [ID, DS]


def _normalize_keys(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[ID] = out[ID].astype(str)
    out[DS] = pd.to_datetime(out[DS]).astype("datetime64[ns]")
    return out


# ----------------------------------------------------------------------------- validation
def validate_inputs(
    raw_target: pd.DataFrame, raw_features: pd.DataFrame, parameters: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pandera-validate the target and (only when declared) the feature columns.

    Checks required columns and dtypes, no duplicate ``(unique_id, ds)``, and timestamps on the
    source frequency grid. Returns the target and the declared feature columns (keys only when
    the run is univariate).
    """
    run = RunConfig.from_params(parameters)
    freq = run.source_frequency.freq
    target = input_schema([], freq).validate(_normalize_keys(raw_target[[ID, DS, Y]]), lazy=True)

    names = run.feature_names
    missing = [c for c in names if c not in raw_features.columns]
    if missing:
        raise ValueError(
            f"dataset {run.dataset!r} declares features {missing} in parameters_features.yml "
            "but the raw features frame doesn't have them"
        )
    features = _normalize_keys(raw_features[[ID, DS, *names]])
    if names:
        features = input_schema(names, freq, target=False).validate(features, lazy=True)
        logger.info("Validated %d feature column(s): %s", len(names), names)
    else:
        logger.info("No features in use (univariate run)")
    return target.sort_values(KEYS, ignore_index=True), features


# ----------------------------------------------------------------------------- trimming
def trim_leading_zeros(
    target: pd.DataFrame, parameters: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop zeros before each series' first non-zero value (vectorized)."""
    run = RunConfig.from_params(parameters)
    df = target.sort_values(KEYS, ignore_index=True)
    if not run.ingestion.trim_leading_zeros:
        report = pd.DataFrame({ID: df[ID].unique(), "leading_zeros_trimmed": 0})
        return df, report
    started = df[Y].fillna(0).ne(0).groupby(df[ID]).cummax()
    trimmed_counts = (~started).groupby(df[ID]).sum().astype("int64")
    report = trimmed_counts.rename("leading_zeros_trimmed").rename_axis(ID).reset_index()
    out = df[started.to_numpy()].reset_index(drop=True)
    total = int(report["leading_zeros_trimmed"].sum())
    n_series = int((report["leading_zeros_trimmed"] > 0).sum())
    logger.info("Trimmed %d leading-zero observations across %d series", total, n_series)
    for uid, n in report.loc[report["leading_zeros_trimmed"] > 0].itertuples(index=False):
        logger.debug("  %s: trimmed %d leading zeros", uid, n)
    all_zero = set(report[ID]) - set(out[ID].unique())
    if all_zero:
        logger.warning(
            "%d series are all zeros and were removed: %s", len(all_zero), sorted(all_zero)
        )
    return out, report


# ----------------------------------------------------------------------------- gaps
def _apply_fill(df: pd.DataFrame, cols: list[str], strategy: GapFillStrategy) -> pd.DataFrame:
    if not cols or strategy == "nan":
        return df
    if strategy == "zero":
        df[cols] = df[cols].fillna(0.0)
    else:  # ffill, then bfill so leading gaps of a series are covered too
        g = df.groupby(ID)[cols]
        df[cols] = g.ffill()
        df[cols] = df.groupby(ID)[cols].bfill()
    return df


def fill_gaps(
    target: pd.DataFrame, features: pd.DataFrame, parameters: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Insert missing timestamps per series and fill them explicitly; attach features.

    Gaps inside a series are filled with ``ingestion.gap_fill.target``. With the hierarchy
    enabled every series is also extended to the common last timestamp, so every node shares the
    same forecast origin and backtest cutoffs (reconciliation requires it). That tail means "not
    sold" (a discontinued item), not "missing", so it is always zero whatever the gap-fill
    strategy: ``ffill`` would invent demand and ``nan`` would break model fitting. Extended
    periods are reported in ``end_padded``.
    """
    run = RunConfig.from_params(parameters)
    freq = run.source_frequency.freq
    own_end = target.groupby(ID)[DS].max()
    end = "global" if run.hierarchy.enabled else "per_serie"
    filled = uf_fill_gaps(target, freq=freq, start="per_serie", end=end)
    filled = _normalize_keys(filled)
    padded = (filled[DS] > filled[ID].map(own_end)).to_numpy()
    gap_rows = (
        filled[Y].isna()
        & ~padded
        & ~filled.set_index(KEYS).index.isin(target.loc[target[Y].isna()].set_index(KEYS).index)
    )
    report = pd.DataFrame(
        {
            "gaps_filled": gap_rows.groupby(filled[ID]).sum().astype("int64"),
            "end_padded": pd.Series(padded, index=filled.index).groupby(filled[ID]).sum(),
        }
    )
    report = report.astype("int64").rename_axis(ID).reset_index()
    filled.loc[padded, Y] = 0.0
    filled = _apply_fill(filled, [Y], run.ingestion.gap_fill.target)
    if padded.any():
        logger.info(
            "Extended %d series that end early to the common last timestamp with zeros "
            "(%d periods)",
            int((report["end_padded"] > 0).sum()),
            int(padded.sum()),
        )

    names = run.feature_names
    if names:
        filled = filled.merge(features, on=KEYS, how="left", validate="one_to_one")
        n_missing = int(filled[names].isna().sum().sum())
        filled = _apply_fill(filled, names, run.ingestion.gap_fill.features)
        logger.info(
            "Feature values missing over history: %d (filled with %s)",
            n_missing,
            run.ingestion.gap_fill.features,
        )
    logger.info(
        "Filled %d missing timestamps across %d series (target strategy: %s)",
        int(report["gaps_filled"].sum()),
        int((report["gaps_filled"] > 0).sum()),
        run.ingestion.gap_fill.target,
    )
    return filled.sort_values(KEYS, ignore_index=True), report


# ----------------------------------------------------------------------------- frequency
def resample_to_frequency(
    history: pd.DataFrame, features: pd.DataFrame, parameters: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Resample history and known-future features from the source to the run frequency.

    Identity when they match. Otherwise (e.g. daily -> monthly) the target is summed and each
    feature uses its configured ``agg``; incomplete edge periods of the history are dropped (see
    :func:`ml_pipelines.forecasting.resampling.resample_history`) and feature periods with
    missing source values become NaN, so an incomplete horizon fails the future-features check
    later.
    Returns ``(history, features, resample_report)``.
    """
    run = RunConfig.from_params(parameters)
    src, dst = run.source_frequency, run.frequency
    names = run.feature_names
    if src.freq == dst.freq:
        report = pd.DataFrame({ID: history[ID].unique(), "partial_periods_dropped": 0})
        return history, features[[ID, DS, *names]], report
    aggs = {f.name: f.agg for f in run.features}
    out, report = resample_history(history, Y, aggs, src.freq, dst.freq)
    future = resample_features(features, aggs, src.freq, dst.freq)
    logger.info(
        "Resampled %s -> %s: %d -> %d history rows (target: sum; features: %s)",
        src.name,
        dst.name,
        len(history),
        len(out),
        aggs or "none",
    )
    return out.sort_values(KEYS, ignore_index=True), future, report


# ----------------------------------------------------------------------------- history window
def enforce_history_window(
    history: pd.DataFrame, parameters: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cap history length (optional) and drop or flag series too short for the backtest.

    Minimum history = backtest span (``h + step × (n_windows − 1)``) + 2 × season_length, after
    trimming leading zeros. Models needing more training data are skipped per series by the
    backends.
    """
    run = RunConfig.from_params(parameters)
    df = history.sort_values(KEYS, ignore_index=True)
    cap = run.ingestion.max_history_periods
    if cap:
        from_end = df.groupby(ID).cumcount(ascending=False)
        df = df[(from_end < cap).to_numpy()].reset_index(drop=True)

    min_len = run.frequency.min_history
    lengths = df.groupby(ID).size()
    short = lengths[lengths < min_len]
    report = lengths.rename("history_length").rename_axis(ID).reset_index()
    report["short_history"] = report["history_length"] < min_len
    report["dropped_short_history"] = report["short_history"] & (
        run.ingestion.short_history == "drop"
    )
    if len(short):
        logger.warning(
            "%d series have fewer than %d observations (backtest span %d + 2 × season %d) "
            "and were %s: %s",
            len(short),
            min_len,
            run.frequency.backtest_span,
            run.frequency.season_length,
            "dropped" if run.ingestion.short_history == "drop" else "flagged",
            short.index.tolist()[:20],
        )
        if run.ingestion.short_history == "drop":
            df = df[~df[ID].isin(short.index)].reset_index(drop=True)
    if df.empty:
        raise ValueError(
            f"no series left with at least {min_len} observations; shorten the backtest or horizon"
        )
    return df, report


# ----------------------------------------------------------------------------- hierarchy
def build_hierarchy(
    history: pd.DataFrame, series_meta: pd.DataFrame, parameters: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build every node of every level; return (history, hierarchy_tags, summing_matrix).

    With ``hierarchy.enabled`` the bottom series are aggregated with
    ``hierarchicalforecast.utils.aggregate`` (target summed, features by ``agg``): the history
    then holds every node with its ``hier_level``, the tags map nodes to levels and the summing
    matrix maps bottom series to nodes. Otherwise every series is a ``"bottom"`` node, the tags
    carry the metadata and the summing matrix is empty.
    """
    run = RunConfig.from_params(parameters)
    meta = series_meta.astype({ID: str})
    cols = [ID, DS, Y, HIER_LEVEL, *run.feature_names]
    if not run.hierarchy.enabled:
        out = history.copy()
        out[HIER_LEVEL] = BOTTOM_LEVEL
        tags = pd.DataFrame({ID: out[ID].unique(), HIER_LEVEL: BOTTOM_LEVEL})
        tags = tags.merge(meta, on=ID, how="left")
        summing_matrix = pd.DataFrame({ID: pd.Series(dtype=str)})
        return out[cols], tags, summing_matrix

    nodes, summing_matrix, tags = aggregate_hierarchy(history, meta, run.hierarchy, run.features)
    counts = tags.groupby(HIER_LEVEL, sort=False).size()
    logger.info(
        "Hierarchy: %d nodes from %d bottom series (%s)",
        len(tags),
        history[ID].nunique(),
        ", ".join(f"{lv}: {n}" for lv, n in counts.items()),
    )
    tags = tags.merge(meta, on=ID, how="left")
    return nodes[cols], tags, summing_matrix


# ----------------------------------------------------------------------------- future features
def _fill_padded_future(
    future: pd.DataFrame, features: pd.DataFrame, padded: set[str], names: list[str]
) -> pd.DataFrame:
    """Future features of end-padded (discontinued) series: their last known values, else 0.

    Such a series has no future rows in the source (it is no longer sold), and its demand
    forecast is effectively zero, so carrying its last values forward only keeps the feature
    matrix complete; it must not fail the run.
    """
    rows = future[ID].isin(padded).to_numpy() & future[names].isna().any(axis=1).to_numpy()
    if not rows.any():
        return future
    known = features[features[ID].isin(padded)].sort_values([ID, DS])
    last = known.groupby(ID)[names].last()  # last non-null value per column
    filled = future.loc[rows, [ID, *names]].set_index(ID)
    filled = filled.fillna(last.reindex(filled.index)).fillna(0.0)
    future.loc[rows, names] = filled[names].to_numpy()
    logger.info(
        "Filled future features of %d discontinued (end-padded) series with their last values",
        future.loc[rows, ID].nunique(),
    )
    return future


def build_future_features(
    history: pd.DataFrame,
    features: pd.DataFrame,
    series_meta: pd.DataFrame,
    gap_report: pd.DataFrame,
    parameters: dict[str, Any],
) -> pd.DataFrame:
    """Known-future features for the full horizon of every node.

    ``features`` are bottom-level values at the run frequency. With the hierarchy enabled they
    are aggregated to every node with each feature's ``agg``. Fails loudly if any series is
    missing horizon steps or has missing values, except series that were end-padded with the
    hierarchy (discontinued items, ``gap_report.end_padded > 0``): those carry their last known
    values forward. Returns an empty keys-only frame when the run is univariate (the frame is
    then never used).
    """
    run = RunConfig.from_params(parameters)
    names = run.feature_names
    if not names:
        return pd.DataFrame({ID: pd.Series(dtype=str), DS: pd.Series(dtype="datetime64[ns]")})
    hierarchical = run.hierarchy.enabled
    bottom_hist = history[history[ID].isin(features[ID].unique())] if hierarchical else history
    last = bottom_hist.groupby(ID)[DS].max()
    grid = make_future_dataframe(
        uids=pd.Series(last.index, name=ID),
        last_times=pd.Index(last.to_numpy()),
        freq=run.frequency.freq,
        h=run.frequency.horizon,
    )
    grid = _normalize_keys(cast(pd.DataFrame, grid))  # utilsforecast types a pandas/polars union
    future = grid.merge(_normalize_keys(features), on=KEYS, how="left", validate="one_to_one")
    if hierarchical and "end_padded" in gap_report:
        padded = set(gap_report.loc[gap_report["end_padded"] > 0, ID].astype(str))
        future = _fill_padded_future(future, _normalize_keys(features), padded, names)
    incomplete = future[names].isna().any(axis=1)
    if incomplete.any():
        bad = future.loc[incomplete, ID].unique()
        raise ValueError(
            f"future features are missing or incomplete for {len(bad)} series over the "
            f"{run.frequency.horizon}-step {run.frequency.name} horizon (features {names}); e.g. "
            f"{bad[:5].tolist()}. Every declared feature must be known for the full horizon "
            "(after resampling, every source period of each forecast period), or run with "
            "use_features=false."
        )
    if hierarchical:
        future, _, _ = aggregate_hierarchy(
            future, series_meta.astype({ID: str}), run.hierarchy, run.features, with_target=False
        )
        missing_nodes = sorted(set(history[ID]) - set(future[ID]))
        if missing_nodes:
            raise ValueError(f"no future features for nodes {missing_nodes[:5]}")
    return future[[ID, DS, *names]].sort_values(KEYS, ignore_index=True)


# ----------------------------------------------------------------------------- report
def build_ingestion_report(
    trim_report: pd.DataFrame,
    gap_report: pd.DataFrame,
    resample_report: pd.DataFrame,
    history_report: pd.DataFrame,
) -> pd.DataFrame:
    """One row per bottom-level series: what ingestion did to it and whether it is used."""
    report = (
        trim_report.merge(gap_report, on=ID, how="outer")
        .merge(resample_report, on=ID, how="outer")
        .merge(history_report, on=ID, how="outer")
    )
    report["partial_periods_dropped"] = report["partial_periods_dropped"].fillna(0).astype("int64")
    report["all_zero_removed"] = report["history_length"].isna()
    report["gaps_filled"] = report["gaps_filled"].fillna(0).astype("int64")
    if "end_padded" in report:
        report["end_padded"] = report["end_padded"].fillna(0).astype("int64")
    report["history_length"] = report["history_length"].fillna(0).astype("int64")
    for col in ("short_history", "dropped_short_history"):
        report[col] = report[col].astype("boolean").fillna(False).astype(bool)
    report["leading_zeros_trimmed"] = report["leading_zeros_trimmed"].fillna(0).astype("int64")
    report["used"] = ~report["all_zero_removed"] & ~report["dropped_short_history"]
    return report.sort_values(ID, ignore_index=True)


__all__ = [
    "build_future_features",
    "build_hierarchy",
    "build_ingestion_report",
    "enforce_history_window",
    "fill_gaps",
    "resample_to_frequency",
    "trim_leading_zeros",
    "validate_inputs",
]
