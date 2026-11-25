"""Bookkeeping shared by adapters: interval levels, exog handling, result assembly."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import pandas as pd

from ml_pipelines.forecasting.columns import (
    CUTOFF,
    DS,
    FAILURE_COLUMNS,
    ID,
    MODEL,
    YHAT,
    Y,
    empty_failures,
    required_levels,
)
from ml_pipelines.forecasting.config import ModelSpec, RunConfig
from ml_pipelines.forecasting.models.base import FITTED_COLUMNS, empty_standard, split_invalid
from ml_pipelines.forecasting.models.failures import IsolatedResult, LibraryCall, run_isolated

logger = logging.getLogger(__name__)


def as_pandas(frame: Any) -> pd.DataFrame:
    """Nixtla libraries type their outputs as a pandas/polars union; we always pass pandas."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"expected a pandas DataFrame from the library, got {type(frame)}")
    return frame


def lib_levels(levels: list[float]) -> list[Any]:
    """Integral levels as ints so library column names read ``-lo-80`` (not ``-lo-80.0``)."""
    return [int(lv) if float(lv).is_integer() else lv for lv in levels]


def fitted_to_standard(wide: pd.DataFrame, model_names: Sequence[str]) -> pd.DataFrame:
    """Nixtla wide fitted values -> long ``FITTED_COLUMNS`` frame."""
    keys = [c for c in (ID, DS, CUTOFF, Y) if c in wide.columns]
    long = wide[keys + list(model_names)].melt(
        id_vars=keys, value_vars=list(model_names), var_name=MODEL, value_name=YHAT
    )
    if CUTOFF not in long:
        long[CUTOFF] = pd.Series(pd.NaT, index=long.index, dtype="datetime64[ns]")
    long[ID] = long[ID].astype(str)
    return long[FITTED_COLUMNS].reset_index(drop=True)


def history_exog(df: pd.DataFrame, X_future: pd.DataFrame | None) -> pd.DataFrame | None:
    """For ``forecast``, history values of the exog columns travel inside ``df`` itself."""
    if X_future is None:
        return None
    exog_cols = [c for c in X_future.columns if c not in (ID, DS)]
    missing = [c for c in exog_cols if c not in df.columns]
    if missing:
        raise ValueError(f"history is missing exogenous columns {missing} present in X_future")
    return df[[ID, DS, *exog_cols]]


def subset(frame: pd.DataFrame | None, ids: Sequence[str] | None) -> pd.DataFrame | None:
    if frame is None or ids is None:
        return frame
    return frame[frame[ID].isin(ids)]


class BackendBase:
    """State and result handling common to every adapter.

    Subclasses implement ``min_train_length`` (the fewest training observations a model needs)
    and may override ``group_key`` to split models that can't share one library call.
    """

    def __init__(self, models: Sequence[ModelSpec], run: RunConfig, n_jobs: int = -1) -> None:
        self.specs = list(models)
        self.run = run
        self.n_jobs = n_jobs
        self._fitted = pd.DataFrame(columns=FITTED_COLUMNS)
        self._failures = empty_failures()

    def _levels(self) -> list[Any] | None:
        levels = required_levels(self.run.output)
        return lib_levels(levels) if levels else None

    # ------------------------------------------------------------------ eligibility
    def min_train_length(self, spec: ModelSpec, h: int) -> int:
        """Fewest training observations ``spec`` needs to forecast ``h`` steps."""
        return 1

    def group_key(self, spec: ModelSpec) -> str:
        """Models with different keys run in separate library calls.

        Models that opt out of exog (``use_exog: false``) can't share a call with models that
        use it, because the exog columns are part of the frame the library sees.
        """
        return "exog" if spec.use_exog else "no-exog"

    def exog_view(
        self,
        data: pd.DataFrame,
        x_future: pd.DataFrame | None,
        specs: Sequence[ModelSpec],
        ids: Sequence[str] | None,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """The frames for one library call: exog columns are dropped for ``use_exog: false``."""
        if specs[0].use_exog:
            part = subset(data, ids)
            assert part is not None
            return part, subset(x_future, ids)
        part = subset(data[[ID, DS, Y]], ids)
        assert part is not None
        return part, None

    def plan_calls(
        self, data: pd.DataFrame, h: int, span: int, stage: str
    ) -> tuple[list[tuple[list[ModelSpec], list[str] | None]], pd.DataFrame]:
        """Group models by the series they can handle, before calling the library.

        A (series, model) pair whose training data (history minus ``span`` held-out periods in
        the earliest backtest fold) is shorter than ``min_train_length`` is left out up front and
        recorded as a failure, so it never sends the batch down the error path. Returns
        ``[(models, series ids or None for all)]`` and the skipped pairs. When every series fits
        every model this is a single group, i.e. a single vectorized call.
        """
        train = data.groupby(ID).size() - span
        groups: dict[tuple[str, tuple[str, ...] | None], list[ModelSpec]] = {}
        skipped = []
        for spec in self.specs:  # loop over models (a handful), vectorized over series
            need = self.min_train_length(spec, h)
            ok = train >= need
            if not ok.all():
                short = train[~ok]
                where = " in the earliest backtest fold" if span else ""
                skipped.append(
                    pd.DataFrame(
                        {
                            ID: short.index.astype(str),
                            MODEL: spec.name,
                            "stage": stage,
                            "error": f"insufficient history: needs {need} training observations"
                            + where
                            + ", has "
                            + short.clip(lower=0).astype(str).to_numpy(),
                        }
                    )
                )
            eligible = None if ok.all() else tuple(train.index[ok.to_numpy()])
            if eligible == ():
                continue
            groups.setdefault((self.group_key(spec), eligible), []).append(spec)
        failures = (
            pd.concat(skipped, ignore_index=True)[FAILURE_COLUMNS] if skipped else empty_failures()
        )
        if not failures.empty:
            logger.info(
                "%s: skipped %d series × model pairs with too little history: %s",
                stage,
                len(failures),
                failures.groupby(MODEL)[ID].count().to_dict(),
            )
        plan = [(specs, None if ids is None else list(ids)) for (_, ids), specs in groups.items()]
        return plan, failures

    def _execute(
        self, call: LibraryCall, data: pd.DataFrame, h: int, span: int, stage: str, fitted: bool
    ) -> pd.DataFrame:
        """Plan eligible groups, run each with failure isolation, and assemble the result."""
        plan, skipped = self.plan_calls(data, h, span, stage)
        all_ids = sorted(data[ID].unique())
        merged = IsolatedResult()
        for specs, ids in plan:
            res = run_isolated(
                call,
                specs,
                all_ids if ids is None else ids,
                stage=stage,
                enabled=self.run.failure_isolation.enabled,
                whole_batch=ids is None,
            )
            merged.predictions += res.predictions
            merged.fitted += res.fitted
            merged.failures += res.failures
        return self._finish(merged, stage, fitted, skipped)

    def _finish(
        self,
        result: IsolatedResult,
        stage: str,
        fitted: bool,
        skipped: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        preds = (
            pd.concat(result.predictions, ignore_index=True)
            if result.predictions
            else empty_standard(self.run.output)
        )
        preds, invalid = split_invalid(preds, stage)
        frames = [
            f for f in (skipped, result.failures_frame(), invalid) if f is not None and not f.empty
        ]
        self._failures = pd.concat(frames, ignore_index=True) if frames else empty_failures()
        if fitted:
            self._fitted = (
                pd.concat(result.fitted, ignore_index=True)
                if result.fitted
                else pd.DataFrame(columns=FITTED_COLUMNS)
            )
        return preds

    def fitted_values(self) -> pd.DataFrame:
        return self._fitted

    @property
    def failures(self) -> pd.DataFrame:
        return self._failures
