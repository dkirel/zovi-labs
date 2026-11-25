from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
import statsforecast.models as sf_models

from ml_pipelines.forecasting.config import ModelSpec, OutputConfig, RunConfig
from ml_pipelines.forecasting.models.base import merge_exog, split_invalid, wide_to_standard
from ml_pipelines.forecasting.models.failures import CallResult, run_isolated
from ml_pipelines.forecasting.models.registry import build_backends

SPECS = [
    ModelSpec.model_validate({"name": "good", "backend": "x", "class": "X"}),
    ModelSpec.model_validate({"name": "flaky", "backend": "x", "class": "X"}),
]
IDS = [f"s{i}" for i in range(8)]


def _fake_call(bad_series: set[str]) -> Any:
    """Library stand-in: model 'flaky' raises whenever a bad series is in the batch."""
    calls: list[tuple[list[str], list[str] | None]] = []

    def call(specs: Sequence[ModelSpec], ids: Sequence[str] | None) -> CallResult:
        names = [s.name for s in specs]
        batch = list(ids) if ids is not None else IDS
        calls.append((names, None if ids is None else list(ids)))
        if "flaky" in names and bad_series & set(batch):
            raise RuntimeError("boom")
        rows = [{"unique_id": u, "model": m, "yhat": 1.0} for u in batch for m in names]
        return CallResult(pd.DataFrame(rows))

    return call, calls


def test_run_isolated_happy_path_is_one_call() -> None:
    call, calls = _fake_call(set())
    out = run_isolated(call, SPECS, IDS, stage="cv")
    assert len(calls) == 1
    assert not out.failures


def test_run_isolated_isolates_failing_series_and_model() -> None:
    call, _ = _fake_call({"s3", "s6"})
    out = run_isolated(call, SPECS, IDS, stage="cv")
    preds = pd.concat(out.predictions)
    failures = out.failures_frame()
    assert sorted(failures["unique_id"]) == ["s3", "s6"]
    assert set(failures["model"]) == {"flaky"}
    assert set(failures["stage"]) == {"cv"}
    flaky_ok = set(preds.loc[preds["model"] == "flaky", "unique_id"])
    assert flaky_ok == set(IDS) - {"s3", "s6"}
    assert set(preds.loc[preds["model"] == "good", "unique_id"]) == set(IDS)


def test_run_isolated_disabled_reraises() -> None:
    call, _ = _fake_call({"s1"})
    with pytest.raises(RuntimeError, match="boom"):
        run_isolated(call, SPECS, IDS, stage="cv", enabled=False)


class _ExplodingNaive(sf_models.Naive):
    """Naive that fails on any series containing the sentinel value."""

    def _check(self, y: np.ndarray) -> None:
        if np.nanmax(y) >= SENTINEL:
            raise ValueError("sentinel series")

    def fit(self, y: np.ndarray, X: Any = None) -> Any:
        self._check(y)
        return super().fit(y, X)

    # statsforecast inspects this signature (e.g. for ``level``), so mirror it exactly
    def forecast(  # type: ignore[override]
        self,
        y: np.ndarray,
        h: int,
        X: Any = None,
        X_future: Any = None,
        level: Any = None,
        fitted: bool = False,
    ) -> Any:
        self._check(y)
        return super().forecast(y, h, X=X, X_future=X_future, level=level, fitted=fitted)


SENTINEL = 1e9


def test_backend_isolates_failing_series_and_continues(
    make_params_fn: Any, history: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sf_models, "ExplodingNaive", _ExplodingNaive, raising=False)
    params = make_params_fn(use_features=False)
    params["models"] = [
        {"name": "naive", "backend": "statsforecast", "class": "Naive"},
        {"name": "exploding", "backend": "statsforecast", "class": "ExplodingNaive"},
    ]
    (backend,) = build_backends(RunConfig.from_params(params))
    df = history[["unique_id", "ds", "y"]].copy()
    bad = sorted(df["unique_id"].unique())[2]
    df.loc[(df["unique_id"] == bad) & (df["ds"] == df["ds"].min()), "y"] = SENTINEL

    out = backend.cross_validate(df, 7, 1, step_size=7)

    assert backend.failures[["unique_id", "model"]].values.tolist() == [[bad, "exploding"]]
    exploding_ids = set(out.loc[out["model"] == "exploding", "unique_id"])
    assert exploding_ids == set(df["unique_id"]) - {bad}
    assert set(out.loc[out["model"] == "naive", "unique_id"]) == set(df["unique_id"])


def test_split_invalid_drops_whole_series_model() -> None:
    frame = pd.DataFrame(
        {
            "unique_id": ["a", "a", "b", "b"],
            "model": ["m", "m", "m", "m"],
            "yhat": [1.0, np.nan, 2.0, 3.0],
        }
    )
    valid, failed = split_invalid(frame, "forecast")
    assert valid["unique_id"].tolist() == ["b", "b"]
    assert failed.to_dict("records") == [
        {"unique_id": "a", "model": "m", "stage": "forecast", "error": "non-finite forecast"}
    ]


def test_wide_to_standard_derives_quantiles_and_clips() -> None:
    out = OutputConfig(quantiles=[0.1, 0.5, 0.9], interval_levels=[80])
    wide = pd.DataFrame(
        {
            "unique_id": ["a"],
            "ds": pd.to_datetime(["2024-01-01"]),
            "m": [2.0],
            "m-lo-80": [-1.0],
            "m-hi-80": [5.0],
        }
    )
    std = wide_to_standard(wide, ["m"], out)
    row = std.iloc[0]
    assert row["lo_80"] == 0.0  # clipped
    assert (row["q10"], row["q50"], row["q90"]) == (0.0, 2.0, 5.0)
    assert pd.isna(row["cutoff"]) and pd.isna(row["y"])


def test_merge_exog_rejects_missing_feature_values() -> None:
    df = pd.DataFrame({"unique_id": ["a"], "ds": pd.to_datetime(["2024-01-01"]), "y": [1.0]})
    X = df[["unique_id", "ds"]].assign(promo=np.nan)
    with pytest.raises(ValueError, match="missing values"):
        merge_exog(df, X)
    assert list(merge_exog(df, None).columns) == ["unique_id", "ds", "y"]


def test_all_models_failing_returns_empty_standard_frame(
    make_params_fn: Any, history: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sf_models, "ExplodingNaive", _ExplodingNaive, raising=False)
    params = make_params_fn(use_features=False)
    params["models"] = [
        {"name": "exploding", "backend": "statsforecast", "class": "ExplodingNaive"}
    ]
    (backend,) = build_backends(RunConfig.from_params(params))
    df = history[["unique_id", "ds", "y"]].assign(y=SENTINEL)
    out = backend.forecast(df, 7)
    assert out.empty
    assert list(out.columns)[:6] == ["unique_id", "ds", "cutoff", "model", "y", "yhat"]
    assert set(backend.failures["unique_id"]) == set(df["unique_id"])


def test_statsforecast_accepts_dotted_class_path(
    make_params_fn: Any, history: pd.DataFrame
) -> None:
    params = make_params_fn(use_features=False)
    params["models"] = [
        {"name": "naive", "backend": "statsforecast", "class": "statsforecast.models.Naive"}
    ]
    (backend,) = build_backends(RunConfig.from_params(params))
    assert set(backend.forecast(history[["unique_id", "ds", "y"]], 7)["model"]) == {"naive"}


def test_mlforecast_rejects_unknown_feature_keys(make_params_fn: Any) -> None:
    params = make_params_fn()
    params["models"] = [
        {"name": "lgbm", "backend": "mlforecast", "class": "lightgbm.LGBMRegressor",
         "features": {"lags": [1], "lag_transforms": {}}}
    ]  # fmt: skip
    with pytest.raises(ValueError, match="unsupported features keys"):
        build_backends(RunConfig.from_params(params))
