"""Shared fixtures. Every test uses the synthetic generator and runs without network access."""

from __future__ import annotations

import copy
import ipaddress
import os
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from ml_pipelines.forecasting.config import RunConfig
from ml_pipelines.forecasting.datasets.base import SourceData
from ml_pipelines.forecasting.datasets.synthetic import generate_synthetic

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONF_BASE = PROJECT_ROOT / "conf" / "base"

os.environ.setdefault("KEDRO_DISABLE_TELEMETRY", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # no telemetry pings from tests

#: Fast model set for unit tests: one model per behaviour we need to cover
#: (native intervals, conformal intervals, exog-aware statsforecast, global ML model).
FAST_MODELS: list[dict[str, Any]] = [
    {"name": "naive", "backend": "statsforecast", "class": "Naive"},
    {
        "name": "seasonal_naive",
        "backend": "statsforecast",
        "class": "SeasonalNaive",
        "params": {"season_length": "auto"},
    },
    {
        "name": "auto_arima",
        "backend": "statsforecast",
        "class": "AutoARIMA",
        "params": {"season_length": "auto", "max_p": 1, "max_q": 1, "max_P": 0, "max_Q": 0},
    },
    {
        "name": "croston_tsb",
        "backend": "statsforecast",
        "class": "TSB",
        "params": {"alpha_d": 0.2, "alpha_p": 0.2},
        "frequencies": ["daily"],
    },
    {
        "name": "lgbm_global",
        "backend": "mlforecast",
        "class": "lightgbm.LGBMRegressor",
        "params": {
            "n_estimators": 20,
            "num_leaves": 8,
            "verbosity": -1,
            "random_state": 0,
            "deterministic": True,
            "force_row_wise": True,
            "n_jobs": 1,
        },
        "features": {"lags": [1, 7], "date_features": ["dayofweek"]},
        "frequencies": ["daily"],
    },
]

SMALL_SYNTHETIC: dict[str, Any] = {
    "n_states": 1,
    "stores_per_state": 2,
    "n_depts": 1,
    "items_per_dept": 3,
    "n_periods": 120,
    "start": "2024-01-01",
    "intermittent_share": 0.0,
    "leading_zeros_share": 0.0,
    "seed": 7,
}


def load_base_params() -> dict[str, Any]:
    """Every ``parameters*.yml`` under ``conf/base`` (all families), as ``kedro run`` loads them.

    Kedro rejects a top-level key defined in two files, so clashes fail here too.
    """
    params: dict[str, Any] = {}
    for path in sorted(CONF_BASE.rglob("parameters*.yml")):
        loaded = yaml.safe_load(path.read_text()) or {}
        clash = params.keys() & loaded.keys()
        assert not clash, f"duplicate parameter keys {sorted(clash)} in {path}"
        params.update(loaded)
    return params


#: Small two-state hierarchy: 4 bottom series + total + 2 states + 2 stores + 2 depts = 11 nodes.
HIER_SYNTHETIC: dict[str, Any] = {
    **SMALL_SYNTHETIC,
    "n_states": 2,
    "stores_per_state": 1,
    "n_depts": 1,
    "items_per_dept": 2,
}


def make_params(*, hierarchical: bool = False, **overrides: Any) -> dict[str, Any]:
    """Base config shrunk for fast tests; keyword overrides replace top-level keys.

    Unit tests run flat by default (``hierarchical=True`` enables the configured hierarchy on a
    small two-state synthetic dataset); the end-to-end tests also cover the shipped config.
    """
    params = copy.deepcopy(load_base_params())
    params["compute"] = {"n_jobs": 1}
    params["models"] = copy.deepcopy(FAST_MODELS)
    params["frequencies"]["daily"] = {
        "freq": "D",
        "horizon": 7,
        "season_length": 7,
        "backtest": {"n_windows": 2, "step_size": 7},
    }
    params["frequencies"]["monthly"] = {
        "freq": "MS",
        "horizon": 3,
        "season_length": 12,
        "backtest": {"n_windows": 2, "step_size": 3},
    }  # min history 3 + 3 + 24 = 30 months
    synthetic = HIER_SYNTHETIC if hierarchical else SMALL_SYNTHETIC
    params["datasets"]["synthetic"] = {
        **params["datasets"]["synthetic"],
        **synthetic,
        "frequency_overrides": {
            **params["datasets"]["synthetic"].get("frequency_overrides", {}),
            "monthly": {"n_periods": 1000},
        },
    }
    params["hierarchy"]["enabled"] = hierarchical
    params["reporting"]["plot_sample_size"] = 2
    params.update(overrides)
    return params


@pytest.fixture
def params() -> dict[str, Any]:
    return make_params()


@pytest.fixture
def params_univariate() -> dict[str, Any]:
    return make_params(use_features=False)


@pytest.fixture
def run(params: dict[str, Any]) -> RunConfig:
    return RunConfig.from_params(params)


def synthetic_source(**cfg: Any) -> SourceData:
    return generate_synthetic({**SMALL_SYNTHETIC, **cfg}, freq="D", season_length=7, horizon=7)


@pytest.fixture
def source() -> SourceData:
    return synthetic_source()


@pytest.fixture
def history(source: SourceData) -> pd.DataFrame:
    """Clean daily history with the ``promo`` feature and ``hier_level``."""
    hist = source.target.merge(source.features, on=["unique_id", "ds"], how="left")
    hist["hier_level"] = "bottom"
    return hist


@pytest.fixture
def future_features(source: SourceData, history: pd.DataFrame) -> pd.DataFrame:
    last = history["ds"].max()
    return source.features[source.features["ds"] > last].reset_index(drop=True)


# ----------------------------------------------------------------------------- no network
_ALLOWED_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _is_local(address: Any) -> bool:
    if not isinstance(address, tuple) or not address:
        return True  # AF_UNIX paths etc.
    host = str(address[0])
    if host in _ALLOWED_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail any test that tries to reach a non-loopback address."""
    real_connect = socket.socket.connect

    def guarded(self: socket.socket, address: Any) -> Any:
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_local(address):
            raise RuntimeError(f"tests must not use the network (tried to connect to {address})")
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)
    yield


# ----------------------------------------------------------------------------- hierarchy
def hierarchical_source(**cfg: Any) -> SourceData:
    return generate_synthetic({**HIER_SYNTHETIC, **cfg}, freq="D", season_length=7, horizon=7)


@pytest.fixture
def hier_params() -> dict[str, Any]:
    return make_params(hierarchical=True)


@pytest.fixture
def hier_source() -> SourceData:
    return hierarchical_source()


@pytest.fixture
def hier_data(hier_source: SourceData, hier_params: dict[str, Any]) -> dict[str, Any]:
    """Every node of the small hierarchy, built by the ingestion nodes."""
    from ml_pipelines.forecasting.pipelines.data_ingestion import nodes as ingest

    bottom = hier_source.target.merge(hier_source.features, on=["unique_id", "ds"], how="left")
    history, tags, s_matrix = ingest.build_hierarchy(bottom, hier_source.series_meta, hier_params)
    future = ingest.build_future_features(
        history, hier_source.features, hier_source.series_meta, pd.DataFrame(), hier_params
    )
    return {"history": history, "tags": tags, "S": s_matrix, "future": future}


@pytest.fixture(scope="session")
def hierarchical_source_fn() -> Any:
    """Factory: ``hierarchical_source_fn(**cfg)`` -> small two-state hierarchical source."""
    return hierarchical_source


@pytest.fixture(scope="session")
def make_params_fn() -> Any:
    """Factory: ``make_params_fn(**overrides)`` -> fast test parameters."""
    return make_params


@pytest.fixture
def synthetic_fn() -> Any:
    """Factory: ``synthetic_fn(**cfg)`` -> small synthetic ``SourceData``."""
    return synthetic_source
