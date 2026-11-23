from typing import Any

import pytest
from pydantic import ValidationError

from forecasting.config import IntervalConfig, RunConfig


def test_from_params_resolves_active_frequency_and_features(params: dict[str, Any]) -> None:
    run = RunConfig.from_params(params)
    assert run.frequency.name == "daily"
    assert run.frequency.freq == "D"
    assert run.feature_names == ["promo"]
    assert run.features[0].agg == "sum"
    assert run.has_features
    assert run.features_tag == "features"


def test_min_history_formula(params: dict[str, Any]) -> None:
    run = RunConfig.from_params(params)
    f = run.frequency
    assert f.min_history == f.horizon * f.backtest.n_windows + 2 * f.season_length


def test_use_features_false_forces_univariate(make_params_fn: Any) -> None:
    run = RunConfig.from_params(make_params_fn(use_features=False))
    assert run.features == []
    assert not run.has_features
    assert run.features_tag == "univariate"


@pytest.mark.parametrize("value", ["false", "False", "0", "no"])
def test_use_features_accepts_cli_strings(make_params_fn: Any, value: str) -> None:
    assert not RunConfig.from_params(make_params_fn(use_features=value)).has_features


def test_missing_or_empty_feature_entry_is_univariate(make_params_fn: Any) -> None:
    params = make_params_fn()
    params["features"] = {"synthetic": []}
    assert RunConfig.from_params(params).features == []
    params["features"] = {}
    assert RunConfig.from_params(params).features == []


def test_unknown_frequency_raises(make_params_fn: Any) -> None:
    with pytest.raises(ValueError, match="unknown frequency 'hourly'"):
        RunConfig.from_params(make_params_fn(frequency="hourly"))


def test_weekly_is_config_only(make_params_fn: Any) -> None:
    params = make_params_fn(frequency="weekly")
    params["frequencies"]["weekly"] = {
        "freq": "W-MON",
        "horizon": 13,
        "season_length": 52,
        "backtest": {"n_windows": 3, "step_size": 13},
    }
    run = RunConfig.from_params(params)
    assert run.frequency.freq == "W-MON"
    # daily-only models are filtered out for weekly
    assert {m.name for m in run.active_models} == {"naive", "seasonal_naive", "auto_arima"}


def test_invalid_feature_agg_rejected(make_params_fn: Any) -> None:
    params = make_params_fn()
    params["features"] = {"synthetic": [{"name": "promo", "agg": "median"}]}
    with pytest.raises(ValidationError):
        RunConfig.from_params(params)


def test_duplicate_model_names_rejected(make_params_fn: Any) -> None:
    params = make_params_fn()
    params["models"] = params["models"] + [params["models"][0]]
    with pytest.raises(ValueError, match="duplicate model names"):
        RunConfig.from_params(params)


def test_selection_metrics_must_be_enabled(make_params_fn: Any) -> None:
    params = make_params_fn()
    params["metrics"] = {"enabled": ["mae"], "primary": "mase", "tie_breaker": "wape"}
    with pytest.raises(ValidationError, match="must be listed"):
        RunConfig.from_params(params)


def test_output_validation(make_params_fn: Any) -> None:
    params = make_params_fn()
    params["output"] = {"quantiles": [1.5], "interval_levels": [80]}
    with pytest.raises(ValidationError):
        RunConfig.from_params(params)


def test_use_features_rejects_non_boolean(make_params_fn: Any) -> None:
    with pytest.raises(ValueError, match="expected a boolean"):
        RunConfig.from_params(make_params_fn(use_features="maybe"))
    assert RunConfig.from_params(make_params_fn(use_features=0)).features == []


def test_conformal_windows_default_and_coverage_limits(make_params_fn: Any) -> None:
    run = RunConfig.from_params(make_params_fn())
    assert run.intervals.conformal_windows == 10
    assert IntervalConfig.windows_needed(80) == 4
    assert IntervalConfig.windows_needed(95) == 19
    assert run.intervals.max_covered_level() == pytest.approx(100 * 10 / 11)


def test_conformal_coverage_warnings(make_params_fn: Any) -> None:
    params = make_params_fn()
    params["output"] = {"quantiles": [0.1, 0.9], "interval_levels": [80, 95]}
    warnings = RunConfig.from_params(params).conformal_coverage_warnings()
    assert len(warnings) == 1 and "95%" in warnings[0] and ">= 19" in warnings[0]
    params["intervals"] = {"conformal_windows": 19}
    assert RunConfig.from_params(params).conformal_coverage_warnings() == []
    params["intervals"] = {"conformal_windows": 2}
    assert len(RunConfig.from_params(params).conformal_coverage_warnings()) == 2


def test_use_exog_defaults_to_true(make_params_fn: Any) -> None:
    params = make_params_fn()
    params["models"][0]["use_exog"] = False
    models = RunConfig.from_params(params).models
    assert models[0].use_exog is False and models[1].use_exog is True
