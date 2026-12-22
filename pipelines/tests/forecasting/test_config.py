from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from ml_pipelines.forecasting.config import IntervalConfig, RunConfig, loader_params


def test_from_params_resolves_active_frequency_and_features(params: dict[str, Any]) -> None:
    run = RunConfig.from_params(params)
    assert run.frequency.name == "daily"
    assert run.frequency.freq == "D"
    assert run.feature_names == ["promo"]
    assert run.features[0].agg == "sum"
    assert run.has_features
    assert run.features_tag == "features"


def test_shipped_config_keeps_the_hierarchy_off() -> None:
    """Off in base (the make targets turn it on with hierarchy.enabled=true)."""
    import yaml

    conf = Path(__file__).resolve().parents[2] / "conf" / "base" / "forecasting"
    params: dict[str, Any] = {}
    for path in sorted(conf.glob("parameters*.yml")):
        params.update(yaml.safe_load(path.read_text()) or {})
    run = RunConfig.from_params(params)
    assert not run.hierarchy.enabled and run.hierarchy.selection_level == "all"
    assert run.output.contract_version == "2.0"
    assert run.hierarchy.reconciliation == ["BottomUp", "TopDown", "MinTraceOLS", "MinTraceShrink"]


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


# ----------------------------------------------------------------------------- hierarchy / sources
def test_hierarchy_levels_per_dataset(make_params_fn: Any) -> None:
    m5 = RunConfig.from_params(make_params_fn(dataset="m5", hierarchical=True))
    assert m5.hierarchy.level_names[-1] == "state_id/store_id/dept_id/item_id"
    assert m5.hierarchy.constant_columns == ["total"]
    tourism = RunConfig.from_params(
        make_params_fn(dataset="tourism", frequency="monthly", hierarchical=True)
    )
    assert tourism.hierarchy.bottom_columns == ["state", "zone", "region", "purpose"]
    assert "purpose" in tourism.hierarchy.level_names
    assert tourism.hierarchy.reconciliation == m5.hierarchy.reconciliation  # shared keys kept


def test_hierarchy_validation(make_params_fn: Any) -> None:
    params = make_params_fn(hierarchical=True)
    params["hierarchy"]["selection_level"] = "region"
    with pytest.raises(ValidationError, match="selection_level"):
        RunConfig.from_params(params)
    params = make_params_fn(hierarchical=True)
    params["hierarchy"]["reconciliation"] = ["BottomUp", "ERM"]
    with pytest.raises(ValidationError, match="unknown reconciliation methods"):
        RunConfig.from_params(params)
    params = make_params_fn(hierarchical=True)
    params["hierarchy"]["levels"] = [["total"], ["total"]]
    with pytest.raises(ValidationError, match="duplicate hierarchy levels"):
        RunConfig.from_params(params)
    params = make_params_fn(hierarchical=True)
    params["hierarchy"]["levels"] = []
    with pytest.raises(ValidationError, match="no hierarchy levels"):
        RunConfig.from_params(params)
    params = make_params_fn()  # disabled: levels/selection are not checked
    params["hierarchy"]["selection_level"] = "anything"
    assert not RunConfig.from_params(params).hierarchy.enabled


def test_source_frequency_auto_and_explicit(make_params_fn: Any) -> None:
    assert (
        RunConfig.from_params(make_params_fn(frequency="monthly")).source_frequency.name == "daily"
    )
    tourism = RunConfig.from_params(make_params_fn(dataset="tourism", frequency="monthly"))
    assert tourism.source_frequency.name == "monthly"
    explicit = RunConfig.from_params(
        make_params_fn(frequency="monthly", source_frequency="monthly")
    )
    assert explicit.source_frequency.name == "monthly"
    no_entry = make_params_fn(dataset="favorita")
    assert RunConfig.from_params(no_entry).source_frequency.name == "daily"  # falls back to run


def test_source_future_periods_cover_the_run_horizon(make_params_fn: Any) -> None:
    daily = RunConfig.from_params(make_params_fn())
    assert daily.source_future_periods == daily.frequency.horizon
    monthly = RunConfig.from_params(make_params_fn(frequency="monthly"))  # horizon 3 months
    assert 4 * 28 <= monthly.source_future_periods <= 4 * 31  # horizon + 1 months of days


def test_loader_params_apply_frequency_overrides(make_params_fn: Any) -> None:
    params = make_params_fn(frequency="monthly")
    run = RunConfig.from_params(params)
    loader = loader_params(params, run)
    assert loader["n_periods"] == 1000
    assert "source_frequency" not in loader and "frequency_overrides" not in loader
    daily = make_params_fn()
    assert loader_params(daily, RunConfig.from_params(daily))["n_periods"] == 120

    weekly_synthetic = make_params_fn(frequency="weekly")
    weekly_synthetic_loader = loader_params(
        weekly_synthetic, RunConfig.from_params(weekly_synthetic)
    )
    assert weekly_synthetic_loader["n_periods"] == 1500

    weekly_m5 = make_params_fn(dataset="m5", frequency="weekly")
    weekly_m5_loader = loader_params(weekly_m5, RunConfig.from_params(weekly_m5))
    assert weekly_m5_loader["start_date"] is None
    assert weekly_m5_loader["holdout_periods"] == 0
