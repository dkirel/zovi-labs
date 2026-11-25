from typing import Any

import pytest

from ml_pipelines.forecasting.config import BacktestConfig, FrequencyConfig, ModelSpec, RunConfig
from ml_pipelines.forecasting.models.registry import (
    AUTO_RESOLVERS,
    available_backends,
    build_backends,
    group_by_backend,
    import_object,
    resolve_params,
)

DAILY = FrequencyConfig(
    name="daily",
    freq="D",
    horizon=30,
    season_length=7,
    backtest=BacktestConfig(n_windows=3, step_size=30),
)
MONTHLY = FrequencyConfig(
    name="monthly",
    freq="MS",
    horizon=12,
    season_length=12,
    backtest=BacktestConfig(n_windows=3, step_size=12),
)


def _spec(**kw: Any) -> ModelSpec:
    return ModelSpec.model_validate(
        {"name": "m", "backend": "statsforecast", "class": "AutoETS", **kw}
    )


def test_auto_params_resolve_from_active_frequency() -> None:
    spec = _spec(params={"season_length": "auto", "alpha": 0.1})
    assert resolve_params(spec, DAILY) == {"season_length": 7, "alpha": 0.1}
    assert resolve_params(spec, MONTHLY) == {"season_length": 12, "alpha": 0.1}


def test_auto_param_without_resolver_raises_clear_error() -> None:
    spec = _spec(name="bad", params={"window_size": "auto"})
    with pytest.raises(ValueError, match="'window_size' is set to 'auto' but has no resolver"):
        resolve_params(spec, DAILY)
    assert "window_size" not in AUTO_RESOLVERS


def test_frequency_filter() -> None:
    spec = _spec(frequencies=["daily"])
    assert spec.supports("daily")
    assert not spec.supports("monthly")
    assert _spec().supports("monthly")


def test_group_by_backend_preserves_order() -> None:
    specs = [
        _spec(name="a"),
        _spec(name="b", backend="mlforecast", **{"class": "lightgbm.LGBMRegressor"}),
        _spec(name="c"),
    ]
    groups = group_by_backend(specs)
    assert list(groups) == ["statsforecast", "mlforecast"]
    assert [s.name for s in groups["statsforecast"]] == ["a", "c"]


def test_builtin_backends_registered() -> None:
    assert {"statsforecast", "mlforecast"} <= set(available_backends())


def test_build_backends_one_per_library(run: RunConfig) -> None:
    backends = build_backends(run)
    assert [b.name for b in backends] == ["statsforecast", "mlforecast"]


def test_build_backends_unknown_backend(make_params_fn: Any) -> None:
    params = make_params_fn()
    params["models"] = [{"name": "x", "backend": "prophet", "class": "Prophet"}]
    with pytest.raises(ValueError, match="unknown backend 'prophet'"):
        build_backends(RunConfig.from_params(params))


def test_build_backends_fails_fast_on_bad_auto(make_params_fn: Any) -> None:
    params = make_params_fn()
    params["models"] = [
        {"name": "x", "backend": "statsforecast", "class": "Naive", "params": {"foo": "auto"}}
    ]
    with pytest.raises(ValueError, match="no resolver"):
        build_backends(RunConfig.from_params(params))


def test_no_models_for_frequency(make_params_fn: Any) -> None:
    params = make_params_fn()
    params["models"] = [m for m in params["models"] if m.get("frequencies") == ["daily"]]
    params["frequency"] = "monthly"
    with pytest.raises(ValueError, match="no models are enabled"):
        build_backends(RunConfig.from_params(params))


def test_import_object() -> None:
    assert import_object("collections.OrderedDict").__name__ == "OrderedDict"
    with pytest.raises(ValueError):
        import_object("OrderedDict")
