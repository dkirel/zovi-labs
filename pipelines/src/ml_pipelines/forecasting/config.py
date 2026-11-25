"""Typed run configuration resolved from Kedro parameters.

Every node that needs run-level settings calls :meth:`RunConfig.from_params` on Kedro's
``parameters`` input. This keeps resolution (active frequency, feature list, ``use_features``)
in one place, in code, so each pipeline can run on its own with any ``--params`` override.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

AggName = Literal["sum", "mean", "max", "min", "first", "last"]
GapFillStrategy = Literal["zero", "nan", "ffill"]
IntervalsMethod = Literal["normality", "bootstrap", "permbu"]

#: Reconciliation methods understood by
#: :mod:`ml_pipelines.forecasting.reconciliation` (config names).
RECONCILIATION_METHODS = ("BottomUp", "TopDown", "MinTraceOLS", "MinTraceWLS", "MinTraceShrink")
#: The unreconciled base forecasts, kept as an option when selecting a method.
NO_RECONCILIATION = "none"
#: ``selection_level`` value that averages over every node of every level.
ALL_LEVELS = "all"
#: Keys of a ``datasets.<name>`` entry that configure the pipeline rather than the loader.
DATASET_META_KEYS = ("source_frequency", "frequency_overrides")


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
    contract_version: str = "2.0"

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
    """``parameters_hierarchy.yml`` resolved for the active dataset.

    ``levels`` go top to bottom; the last level is the bottom (one node per series) and must
    contain every column used by the other levels, except constant columns such as ``total``
    that only name an aggregate. A level's name (its ``hier_level`` value) is its columns joined
    with ``/``, e.g. ``state_id/store_id``.
    """

    enabled: bool = False
    levels: list[list[str]] = Field(default_factory=list)
    reconciliation: list[str] = Field(default_factory=list)
    selection_level: str = ALL_LEVELS
    #: hierarchicalforecast probabilistic method for reconciled quantiles/intervals; methods
    #: that don't support it (e.g. TopDown with forecast proportions) fall back to bootstrap
    intervals_method: IntervalsMethod = "normality"
    seed: int = 0

    @field_validator("levels")
    @classmethod
    def _check_levels(cls, v: list[list[str]]) -> list[list[str]]:
        if any(not level for level in v):
            raise ValueError("hierarchy levels must not be empty lists")
        names = ["/".join(level) for level in v]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate hierarchy levels: {names}")
        return v

    @field_validator("reconciliation")
    @classmethod
    def _check_methods(cls, v: list[str]) -> list[str]:
        unknown = sorted(set(v) - set(RECONCILIATION_METHODS))
        if unknown:
            available = list(RECONCILIATION_METHODS)
            raise ValueError(f"unknown reconciliation methods {unknown}; available: {available}")
        return v

    @model_validator(mode="after")
    def _check_enabled(self) -> HierarchyConfig:
        if not self.enabled:
            return self
        if not self.levels:
            raise ValueError("hierarchy.enabled is true but no hierarchy levels are configured")
        if self.selection_level not in (ALL_LEVELS, *self.level_names):
            raise ValueError(
                f"hierarchy.selection_level {self.selection_level!r} must be 'all' or one of "
                f"{self.level_names}"
            )
        return self

    @property
    def level_names(self) -> list[str]:
        return ["/".join(level) for level in self.levels]

    @property
    def bottom_columns(self) -> list[str]:
        return list(self.levels[-1]) if self.levels else []

    @property
    def constant_columns(self) -> list[str]:
        """Level columns absent from the bottom level (e.g. ``total``): one value per dataset."""
        bottom = set(self.bottom_columns)
        return list(dict.fromkeys(c for level in self.levels for c in level if c not in bottom))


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
    def source_future_periods(self) -> int:
        """Source-frequency periods that cover the run horizon.

        Equal to the horizon when no resampling happens. When resampling to a coarser frequency
        it covers ``horizon + 1`` run periods, because a partial last period of history is
        dropped and becomes the first forecast period.
        """
        if self.source_frequency.freq == self.frequency.freq:
            return self.frequency.horizon
        offset = pd.tseries.frequencies.to_offset(self.frequency.freq)
        start = offset.rollback(pd.Timestamp("2000-01-03"))  # pyright: ignore[reportAttributeAccessIssue]
        end = start + offset * (self.frequency.horizon + 1)
        grid = pd.date_range(start, end, freq=self.source_frequency.freq, inclusive="left")
        return len(grid)

    @property
    def features_tag(self) -> str:
        return "features" if self.has_features else "univariate"

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> RunConfig:
        """Resolve a run config from Kedro's full ``parameters`` dict."""
        dataset = str(params["dataset"])
        frequencies = params["frequencies"]
        freq = _frequency(frequencies, str(params["frequency"]))
        source_name = str(params.get("source_frequency", "auto"))
        if source_name == "auto":
            native = dataset_settings(params, dataset).get("source_frequency")
            source_name = str(native) if native else freq.name
        source = _frequency(frequencies, source_name)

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
            hierarchy=HierarchyConfig(**_hierarchy_params(params, dataset)),
            metrics=MetricsConfig(**params["metrics"]),
            models=models,
            n_jobs=int((params.get("compute") or {}).get("n_jobs", -1)),
        )


def dataset_settings(params: Mapping[str, Any], dataset: str) -> dict[str, Any]:
    """The ``datasets.<dataset>`` entry (empty when missing)."""
    return dict((params.get("datasets") or {}).get(dataset) or {})


def loader_params(params: Mapping[str, Any], run: RunConfig) -> dict[str, Any]:
    """Loader arguments for the run's dataset: the dataset entry without pipeline keys, with
    ``frequency_overrides.<run frequency>`` applied on top (e.g. longer synthetic history for
    monthly runs)."""
    settings = dataset_settings(params, run.dataset)
    overrides = (settings.get("frequency_overrides") or {}).get(run.frequency.name) or {}
    base = {k: v for k, v in settings.items() if k not in DATASET_META_KEYS}
    return {**base, **overrides}


def _hierarchy_params(params: Mapping[str, Any], dataset: str) -> dict[str, Any]:
    """``hierarchy`` with ``hierarchy.datasets.<dataset>`` applied on top (e.g. its levels)."""
    hierarchy = dict(params.get("hierarchy") or {})
    per_dataset = hierarchy.pop("datasets", None) or {}
    return {**hierarchy, **(per_dataset.get(dataset) or {})}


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
