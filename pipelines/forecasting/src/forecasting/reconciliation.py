"""Reconcile per-node champion forecasts with hierarchicalforecast.

The only modelling-side module that imports hierarchicalforecast (aggregation lives in
:mod:`forecasting.hierarchy`). It consumes and returns standard frames, so metrics, selection and
reporting stay library-free.

Each node's champion (best backtest model) is reconciled with every configured method, one
method per library call so a method that fails (e.g. TopDown on a grouped hierarchy) is logged
and skipped without affecting the others. Quantiles/intervals are reconciled with the configured
probabilistic method; methods that don't support it fall back to bootstrap.

Non-negative demand (``output.clip_negative``): clipping reconciled forecasts afterwards would
break coherence, so MinTrace runs with ``nonnegative=True`` (a constrained QP) instead.
BottomUp and TopDown are non-negative already because the base forecasts are. The library's
non-negative MinTrace only supports normality intervals, which it then uses.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd
from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.methods import BottomUp, MinTrace, TopDown

from forecasting.columns import (
    CUTOFF,
    DS,
    ID,
    MODEL,
    RECONCILIATION_METHOD,
    YHAT,
    Y,
    hi_col,
    lo_col,
    required_levels,
)
from forecasting.config import HierarchyConfig, OutputConfig
from forecasting.models.base import empty_standard, wide_to_standard

logger = logging.getLogger(__name__)

_CHAMPION = "champion"  # column name the library sees for the per-node champion forecast

#: config name -> factory(nonnegative) for the hierarchicalforecast method
METHOD_FACTORIES: dict[str, Callable[[bool], Any]] = {
    "BottomUp": lambda nonneg: BottomUp(),
    "TopDown": lambda nonneg: TopDown(method="forecast_proportions"),
    "MinTraceOLS": lambda nonneg: MinTrace(method="ols", nonnegative=nonneg),
    "MinTraceWLS": lambda nonneg: MinTrace(method="wls_struct", nonnegative=nonneg),
    "MinTraceShrink": lambda nonneg: MinTrace(method="mint_shrink", nonnegative=nonneg),
}
#: methods whose non-negative variant only supports normality intervals
_NONNEG_NORMALITY_ONLY = {"MinTraceOLS", "MinTraceWLS", "MinTraceShrink"}


def _lib_levels(levels: Sequence[float]) -> list[Any]:
    return [int(lv) if float(lv).is_integer() else lv for lv in levels]


def _to_wide(forecasts: pd.DataFrame, levels: Sequence[float]) -> pd.DataFrame:
    wide = forecasts[[ID, DS]].copy()
    wide[_CHAMPION] = forecasts[YHAT].to_numpy(dtype=float)
    for lv in levels:
        wide[f"{_CHAMPION}-lo-{lv:g}"] = forecasts[lo_col(lv)].to_numpy(dtype=float)
        wide[f"{_CHAMPION}-hi-{lv:g}"] = forecasts[hi_col(lv)].to_numpy(dtype=float)
    return wide


def _rename_method(out: pd.DataFrame, name: str) -> pd.DataFrame:
    """``champion/<library label>[-lo-80]`` columns -> ``<name>[-lo-80]``."""
    reconciled = [c for c in out.columns if c.startswith(f"{_CHAMPION}/")]
    point = min(reconciled, key=len)
    return out[[ID, DS, *reconciled]].rename(
        columns={c: name + c[len(point) :] for c in reconciled}
    )


def _keep_point_inside(wide: pd.DataFrame, name: str, levels: Sequence[float]) -> pd.DataFrame:
    """Widen bounds to contain the point forecast, so ordering the bounds later never moves the
    (coherent) reconciled point forecast."""
    point = wide[name].to_numpy(dtype=float)
    for lv in levels:
        lo, hi = f"{name}-lo-{lv:g}", f"{name}-hi-{lv:g}"
        wide[lo] = np.fmin(wide[lo].to_numpy(dtype=float), point)
        wide[hi] = np.fmax(wide[hi].to_numpy(dtype=float), point)
    return wide


def _call(
    method: str,
    wide: pd.DataFrame,
    fitted: pd.DataFrame | None,
    s_df: pd.DataFrame,
    tags: dict[str, np.ndarray],
    levels: list[Any] | None,
    intervals_method: str,
    seed: int,
    nonnegative: bool,
) -> pd.DataFrame:
    reconciler = HierarchicalReconciliation([METHOD_FACTORIES[method](nonnegative)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # numerical warnings from covariance estimation
        out = reconciler.reconcile(  # typed as a narwhals union; pandas in, pandas out
            Y_hat_df=cast(Any, wide),
            Y_df=cast(Any, fitted),
            S_df=cast(Any, s_df),
            tags=tags,
            level=levels,
            intervals_method=intervals_method,
            seed=seed,
        )
    return cast(pd.DataFrame, out)


def reconcile_champions(
    forecasts: pd.DataFrame,
    fitted: pd.DataFrame | None,
    summing_matrix: pd.DataFrame,
    tags: dict[str, np.ndarray],
    hierarchy: HierarchyConfig,
    output: OutputConfig,
    methods: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Reconcile one forecast origin.

    ``forecasts``: one row per node and step (``unique_id, ds, yhat`` + interval columns) holding
    each node's champion. ``fitted``: in-sample ``unique_id, ds, y, yhat`` of those champions
    (needed by MinTraceShrink and bootstrap intervals; ``None`` disables them).
    Returns a long frame (``unique_id, ds, reconciliation_method, yhat`` + configured quantile and
    interval columns) and the methods that failed with their errors.
    """
    levels = required_levels(output)
    wide = _to_wide(forecasts, levels)
    y_df = None
    if fitted is not None and not fitted.empty:
        y_df = fitted[[ID, DS, Y]].copy()
        y_df[_CHAMPION] = fitted[YHAT].to_numpy(dtype=float)
    lib_levels = _lib_levels(levels) or None
    nonneg = output.clip_negative
    parts, failures = [], []
    for name in methods if methods is not None else hierarchy.reconciliation:
        im = hierarchy.intervals_method
        if nonneg and name in _NONNEG_NORMALITY_ONLY:
            im = "normality"
        try:
            try:
                out = _call(
                    name, wide, y_df, summing_matrix, tags, lib_levels, im, hierarchy.seed, nonneg
                )
            except ValueError as exc:
                if lib_levels is None or im == "bootstrap" or "intervals_method" not in str(exc):
                    raise
                logger.info("%s: %s intervals unsupported, using bootstrap (%s)", name, im, exc)
                out = _call(
                    name,
                    wide,
                    y_df,
                    summing_matrix,
                    tags,
                    lib_levels,
                    "bootstrap",
                    hierarchy.seed,
                    nonneg,
                )
        except Exception as exc:  # library raises bare Exception/ValueError/AssertionError
            logger.warning("Reconciliation method %s failed and is skipped: %s", name, exc)
            failures.append({RECONCILIATION_METHOD: name, "error": f"{type(exc).__name__}: {exc}"})
            continue
        renamed = _keep_point_inside(_rename_method(out, name), name, levels)
        parts.append(wide_to_standard(renamed, [name], output))
    if not parts:
        return empty_reconciled(output), failures
    long = pd.concat(parts, ignore_index=True).rename(columns={MODEL: RECONCILIATION_METHOD})
    return long.drop(columns=[CUTOFF, Y]), failures


def empty_reconciled(output: OutputConfig) -> pd.DataFrame:
    frame = empty_standard(output).rename(columns={MODEL: RECONCILIATION_METHOD})
    return frame.drop(columns=[CUTOFF, Y])


__all__ = ["METHOD_FACTORIES", "RECONCILIATION_METHOD", "empty_reconciled", "reconcile_champions"]
