"""Typed run configuration resolved from Kedro parameters.

Every node that needs run-level settings calls :meth:`RunConfig.from_params` on Kedro's
``parameters`` input. This keeps resolution (active frequency, feature list, ``use_features``)
in one place, in code, so each pipeline can run on its own with any ``--params`` override.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

AggName = Literal["sum", "mean", "max", "min", "first", "last"]
GapFillStrategy = Literal["zero", "nan", "ffill"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class FeatureSpec(_Strict):
    """A known-future exogenous feature and how it rolls up to coarser grains."""

    name: str
    agg: AggName = "sum"


class BacktestConfig(_Strict):
    n_windows: int = Field(ge=1)
    step_size: int = Field(ge=1)


class FrequencyConfig(_Strict):
    """One entry of ``parameters_frequency.yml``."""

    name: str
    freq: str
    horizon: int = Field(ge=1)
    season_length: int = Field(ge=1)
    backtest: BacktestConfig

    @property
    def backtest_span(self) -> int:
        """Periods held out by the earliest backtest fold: ``h + step × (n_windows − 1)``."""
        return self.horizon + self.backtest.step_size * (self.backtest.n_windows - 1)

    @property
    def min_history(self) -> int:
        """Minimum observations per series: the backtest span plus two seasons of training data.

        Equals ``horizon × n_windows + 2 × season_length`` when ``step_size == horizon``.
        Models that need more training data (conformal intervals, long lags) are checked per
        series and model by the backends (``min_train_length``) and skipped up front.
        """
        return self.backtest_span + 2 * self.season_length


class OutputConfig(_Strict):
    """Uncertainty outputs requested in ``parameters_output.yml``."""

    quantiles: list[float] = Field(default_factory=list)
    interval_levels: list[float] = Field(default_factory=list)
    clip_negative: bool = True
    contract_version: str = "1.0"

    @field_validator("quantiles")
    @classmethod
    def _check_quantiles(cls, v: list[float]) -> list[float]:
        if any(not 0 < q < 1 for q in v):
            raise ValueError(f"quantiles must be in (0, 1), got {v}")
        return sorted(set(v))

    @field_validator("interval_levels")
    @classmethod
    def _check_levels(cls, v: list[float]) -> list[float]:
        if any(not 0 < lv < 100 for lv in v):
            raise ValueError(f"interval_levels must be in (0, 100), got {v}")
        return sorted(set(v))


class IntervalConfig(_Strict):
    """How intervals are produced: native where available, or conformal for every model."""

    method: Literal["native", "conformal"] = "native"
    conformal_windows: int = Field(default=10, ge=1)

    def max_covered_level(self) -> float:
        """Highest interval level (%) with a finite-sample conformal coverage guarantee.

        With ``n`` calibration errors per horizon step, the level-``a`` quantile is only
        guaranteed when ``n >= ceil(1 / (1 - a)) - 1``, i.e. ``a <= n / (n + 1)``.
        """
        n = self.conformal_windows
        return 100.0 * n / (n + 1)

    @staticmethod
    def windows_needed(level: float) -> int:
        return math.ceil(1 / (1 - level / 100) - 1e-9) - 1


class GapFillConfig(_Strict):
    target: GapFillStrategy = "zero"
    features: GapFillStrategy = "ffill"


class IngestionConfig(_Strict):
    trim_leading_zeros: bool = True
    gap_fill: GapFillConfig = GapFillConfig()
    short_history: Literal["drop", "flag"] = "drop"
    max_history_periods: int | None = Field(default=None, ge=1)


class FailureIsolationConfig(_Strict):
    enabled: bool = True


class HierarchyConfig(_Strict):
    enabled: bool = False
    levels: list[list[str]] = Field(default_factory=list)
    reconciliation: list[str] = Field(default_factory=list)
    selection_level: str = "all"


class MetricsConfig(_Strict):
    enabled: list[str]
    primary: str = "mase"
    tie_breaker: str = "wape"

    @model_validator(mode="after")
    def _selection_metrics_enabled(self) -> MetricsConfig:
        missing = {self.primary, self.tie_breaker} - set(self.enabled)
        if missing:
            raise ValueError(
                f"selection metrics {sorted(missing)} must be listed in `metrics.enabled`"
            )
        return self


class ModelSpec(_Strict):
    """One entry of ``parameters_models.yml``."""

    name: str
    backend: str
    class_: str = Field(alias="class")
    params: dict[str, Any] = Field(default_factory=dict)
    features: dict[str, Any] | None = None
    frequencies: list[str] | None = None
    #: pass known-future features to this model when the run uses features (only models that
    #: support exog, e.g. AutoARIMA or LightGBM, are affected)
    use_exog: bool = True

    def supports(self, frequency: str) -> bool:
        return self.frequencies is None or frequency in self.frequencies


class RunConfig(_Strict):
    """Everything a node needs to know about the current run."""

    dataset: str
    frequency: FrequencyConfig
    source_frequency: FrequencyConfig
    use_features: bool
    features: list[FeatureSpec]
    output: OutputConfig
    intervals: IntervalConfig
    ingestion: IngestionConfig
    failure_isolation: FailureIsolationConfig
    hierarchy: HierarchyConfig
    metrics: MetricsConfig
    models: list[ModelSpec]
    n_jobs: int = -1

    @property
    def feature_names(self) -> list[str]:
        return [f.name for f in self.features]

    @property
    def has_features(self) -> bool:
        return bool(self.features)

    @property
    def active_models(self) -> list[ModelSpec]:
        """Models enabled for the active frequency."""
        return [m for m in self.models if m.supports(self.frequency.name)]

    def conformal_coverage_warnings(self) -> list[str]:
        """Requested interval levels that conformal intervals can't guarantee (see
        :meth:`IntervalConfig.max_covered_level`). Native intervals are unaffected."""
        limit = self.intervals.max_covered_level()
        n = self.intervals.conformal_windows
        return [
            f"conformal intervals at the {lv:g}% level need conformal_windows >= "
            f"{IntervalConfig.windows_needed(lv)} for their coverage guarantee (have {n}); "
            f"conformal {lv:g}% bounds will under-cover"
            for lv in self.output.interval_levels
            if lv > limit + 1e-9
        ]

    @property
    def features_tag(self) -> str:
        return "features" if self.has_features else "univariate"

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> RunConfig:
        """Resolve a run config from Kedro's full ``parameters`` dict."""
        dataset = str(params["dataset"])
        frequencies = params["frequencies"]
        freq = _frequency(frequencies, str(params["frequency"]))
        source = _frequency(frequencies, str(params.get("source_frequency", freq.name)))

        use_features = _as_bool(params.get("use_features", True))
        declared = (params.get("features") or {}).get(dataset) or []
        features = [FeatureSpec(**f) for f in declared] if use_features else []

        models = [ModelSpec(**m) for m in params.get("models", [])]
        names = [m.name for m in models]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate model names in parameters_models.yml: {dupes}")

        return cls(
            dataset=dataset,
            frequency=freq,
            source_frequency=source,
            use_features=use_features,
            features=features,
            output=OutputConfig(**params.get("output", {})),
            intervals=IntervalConfig(**params.get("intervals", {})),
            ingestion=IngestionConfig(**params.get("ingestion", {})),
            failure_isolation=FailureIsolationConfig(**params.get("failure_isolation", {})),
            hierarchy=HierarchyConfig(**params.get("hierarchy", {})),
            metrics=MetricsConfig(**params["metrics"]),
            models=models,
            n_jobs=int((params.get("compute") or {}).get("n_jobs", -1)),
        )


def _frequency(frequencies: Mapping[str, Any], name: str) -> FrequencyConfig:
    if name not in frequencies:
        raise ValueError(
            f"unknown frequency {name!r}; configured: {sorted(frequencies)} "
            "(add it to parameters_frequency.yml)"
        )
    return FrequencyConfig(name=name, **frequencies[name])


def _as_bool(value: Any) -> bool:
    """Accept booleans and the strings Kedro's ``--params`` may pass through."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "1", "yes"}:
        return True
    if isinstance(value, str) and value.strip().lower() in {"false", "0", "no"}:
        return False
    if isinstance(value, int):
        return bool(value)
    raise ValueError(f"expected a boolean, got {value!r}")
