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

from forecasting.config import RunConfig
from forecasting.datasets.base import SourceData
from forecasting.datasets.synthetic import generate_synthetic

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONF_BASE = PROJECT_ROOT / "conf" / "base"

os.environ.setdefault("KEDRO_DISABLE_TELEMETRY", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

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
    params: dict[str, Any] = {}
    for path in sorted(CONF_BASE.glob("parameters*.yml")):
        params.update(yaml.safe_load(path.read_text()) or {})
    return params


def make_params(**overrides: Any) -> dict[str, Any]:
    """Base config shrunk for fast tests; keyword overrides replace top-level keys."""
    params = copy.deepcopy(load_base_params())
    params["compute"] = {"n_jobs": 1}
    params["models"] = copy.deepcopy(FAST_MODELS)
    params["frequencies"]["daily"] = {
        "freq": "D",
        "horizon": 7,
        "season_length": 7,
        "backtest": {"n_windows": 2, "step_size": 7},
    }
    params["datasets"]["synthetic"] = {**params["datasets"]["synthetic"], **SMALL_SYNTHETIC}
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


@pytest.fixture
def make_params_fn() -> Any:
    """Factory: ``make_params_fn(**overrides)`` -> fast test parameters."""
    return make_params


@pytest.fixture
def synthetic_fn() -> Any:
    """Factory: ``synthetic_fn(**cfg)`` -> small synthetic ``SourceData``."""
    return synthetic_source
