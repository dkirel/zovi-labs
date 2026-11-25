"""Failure isolation for library calls.

The normal path is one vectorized call per library. Only when that call raises do we fall back to
one call per model and then, for a model that still fails, bisect the series set (O(log n) extra
calls per failing series) to isolate the series that break it. Failures are recorded and the run
continues with everything that worked.

Note: for global models (e.g. LightGBM via mlforecast) a bisected retry trains on a subset of
series, so its forecasts can differ slightly from a full-batch fit. This only happens on the
error path and is logged.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import pandas as pd

from ml_pipelines.forecasting.columns import FAILURE_COLUMNS, ID, MODEL
from ml_pipelines.forecasting.config import ModelSpec

logger = logging.getLogger(__name__)


@dataclass
class CallResult:
    """What a library call returns: standard predictions plus optional fitted values."""

    predictions: pd.DataFrame
    fitted: pd.DataFrame | None = None


@dataclass
class IsolatedResult:
    predictions: list[pd.DataFrame] = field(default_factory=list)
    fitted: list[pd.DataFrame] = field(default_factory=list)
    failures: list[dict[str, str]] = field(default_factory=list)

    def add(self, result: CallResult) -> None:
        self.predictions.append(result.predictions)
        if result.fitted is not None:
            self.fitted.append(result.fitted)

    def failures_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.failures, columns=FAILURE_COLUMNS)


# fn(specs, series_ids or None for all series) -> CallResult
LibraryCall = Callable[[Sequence[ModelSpec], Sequence[str] | None], CallResult]


def run_isolated(
    call: LibraryCall,
    specs: Sequence[ModelSpec],
    series_ids: Sequence[str],
    *,
    stage: str,
    enabled: bool = True,
    whole_batch: bool = True,
) -> IsolatedResult:
    """Run ``call`` on ``series_ids``; on error, retry per model and bisect failing series.

    With ``whole_batch=True`` the first call passes ``None`` (all series in the frame, the
    cheapest path); otherwise it passes ``series_ids`` explicitly.
    """
    out = IsolatedResult()
    batch = None if whole_batch else list(series_ids)
    try:
        out.add(call(specs, batch))
        return out
    except Exception as exc:
        if not enabled:
            raise
        logger.warning(
            "%s: vectorized call for %s failed (%s: %s); retrying per model",
            stage,
            [s.name for s in specs],
            type(exc).__name__,
            exc,
        )

    for spec in specs:  # loop over models, error path only
        try:
            out.add(call([spec], batch))
        except Exception as exc:
            logger.warning(
                "%s: model %r failed on the full batch (%s); isolating failing series",
                stage,
                spec.name,
                exc,
            )
            _bisect(call, spec, list(series_ids), stage, out)
    if out.failures:
        logger.warning(
            "%s: %d series × model failures recorded (run continues): %s",
            stage,
            len(out.failures),
            pd.DataFrame(out.failures).groupby(MODEL)[ID].count().to_dict(),
        )
    return out


def _bisect(
    call: LibraryCall,
    spec: ModelSpec,
    ids: list[str],
    stage: str,
    out: IsolatedResult,
) -> None:
    try:
        out.add(call([spec], ids))
        return
    except Exception as exc:
        if len(ids) == 1:
            out.failures.append(
                {
                    ID: ids[0],
                    MODEL: spec.name,
                    "stage": stage,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            logger.info("%s: %s failed on series %s: %s", stage, spec.name, ids[0], exc)
            return
    mid = len(ids) // 2
    _bisect(call, spec, ids[:mid], stage, out)
    _bisect(call, spec, ids[mid:], stage, out)
