"""`kedro run` end to end on synthetic data, with and without features (offline)."""

import shutil
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import pytest
import yaml
from kedro.framework.session import KedroSession
from kedro.framework.startup import bootstrap_project

from forecasting.config import RunConfig
from forecasting.schemas import contract_schema

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture
def project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_params_fn: Any
) -> tuple[Path, dict[str, Any]]:
    """A throwaway copy of the project config with a small, fast parameter override."""
    shutil.copytree(PROJECT / "conf" / "base", tmp_path / "conf" / "base")
    (tmp_path / "conf" / "local").mkdir()
    shutil.copy(PROJECT / "pyproject.toml", tmp_path / "pyproject.toml")
    (tmp_path / "src").mkdir()  # bootstrap_project wants it; the package itself is installed
    params = make_params_fn()
    overrides = {
        k: params[k] for k in ("models", "frequencies", "datasets", "compute", "reporting")
    }
    (tmp_path / "conf" / "local" / "parameters.yml").write_text(yaml.safe_dump(overrides))
    # absolute tracking URI: MLflow caches stores per URI string, so a relative one would be
    # shared between tests in the same process
    mlflow_conf = yaml.safe_load((PROJECT / "conf" / "base" / "mlflow.yml").read_text())
    mlflow_conf["server"]["mlflow_tracking_uri"] = f"sqlite:///{tmp_path / 'mlflow.db'}"
    (tmp_path / "conf" / "local" / "mlflow.yml").write_text(yaml.safe_dump(mlflow_conf))
    monkeypatch.chdir(tmp_path)
    return tmp_path, params


@pytest.mark.parametrize("use_features", [True, False], ids=["features", "univariate"])
def test_kedro_run_end_to_end(project: tuple[Path, dict[str, Any]], use_features: bool) -> None:
    path, params = project
    bootstrap_project(path)
    with KedroSession.create(project_path=path, runtime_params={"use_features": use_features}) as s:
        s.run()
    assert mlflow.active_run() is None  # the run is closed after the session

    tag = "features" if use_features else "univariate"
    out = path / "data" / "07_model_output" / "synthetic" / "daily" / tag
    forecasts = pd.read_parquet(out / "forecasts.parquet")
    run = RunConfig.from_params({**params, "use_features": use_features})
    contract_schema(run.output).validate(forecasts)
    n_series = forecasts["unique_id"].nunique()
    assert n_series == 6
    assert forecasts["is_champion"].sum() == n_series * run.frequency.horizon

    reporting = path / "data" / "08_reporting" / "synthetic" / "daily" / tag
    assert (reporting / "summary.parquet").exists()
    assert len(list((reporting / "forecasts").glob("*.png"))) == 2
    assert len(list((reporting / "diagnostics").glob("*.png"))) == 3

    mlflow.set_tracking_uri(f"sqlite:///{path / 'mlflow.db'}")
    runs = mlflow.search_runs(experiment_names=["forecasting"])
    assert len(runs) == 1
    tags = runs.iloc[0]
    assert tags["tags.dataset"] == "synthetic"
    assert tags["tags.frequency"] == "daily"
    assert tags["tags.use_features"] == str(use_features).lower()
    assert "metrics.headline_metrics.champion_mean_mase" in runs.columns
    artifacts = {a.path for a in mlflow.MlflowClient().list_artifacts(tags["run_id"], "reports")}
    assert {"reports/leaderboard.parquet", "reports/summary.parquet"} <= artifacts


# ----------------------------------------------------------------------------- catalog partition
def _resolved_paths(path: Path, runtime_params: dict[str, Any] | None = None) -> dict[str, str]:
    """Build the context through a session (hooks included) and resolve two catalog paths."""
    bootstrap_project(path)
    with KedroSession.create(project_path=path, runtime_params=runtime_params) as session:
        assert isinstance(session, KedroSession)
        catalog = session.load_context().config_loader["catalog"]
    return {"raw": catalog["raw_target"]["filepath"], "history": catalog["history"]["filepath"]}


def _local_params(path: Path, **extra: Any) -> None:
    file = path / "conf" / "local" / "parameters.yml"
    params = yaml.safe_load(file.read_text())
    params.update(extra)
    file.write_text(yaml.safe_dump(params))


def test_catalog_partition_defaults(project: tuple[Path, dict[str, Any]]) -> None:
    paths = _resolved_paths(project[0])
    assert paths["raw"] == "data/01_raw/synthetic/target.parquet"
    assert paths["history"] == "data/03_primary/synthetic/daily/features/history.parquet"


def test_catalog_partition_follows_runtime_params(project: tuple[Path, dict[str, Any]]) -> None:
    paths = _resolved_paths(project[0], {"dataset": "m5", "use_features": False})
    assert paths["raw"] == "data/01_raw/m5/target.parquet"
    assert paths["history"] == "data/03_primary/m5/daily/univariate/history.parquet"


def test_catalog_partition_follows_parameter_files(project: tuple[Path, dict[str, Any]]) -> None:
    """Changing the selectors in a parameters file (not --params) moves the outputs too."""
    _local_params(project[0], dataset="m5", use_features=False)
    paths = _resolved_paths(project[0])
    assert paths["raw"] == "data/01_raw/m5/target.parquet"
    assert paths["history"] == "data/03_primary/m5/daily/univariate/history.parquet"


def test_dataset_without_features_is_univariate(project: tuple[Path, dict[str, Any]]) -> None:
    """use_features=true on a dataset that declares no features is a univariate run."""
    _local_params(project[0], features={"synthetic": []})
    paths = _resolved_paths(project[0], {"use_features": True})
    assert paths["history"] == "data/03_primary/synthetic/daily/univariate/history.parquet"


def test_invalid_parameters_fail_before_any_node(project: tuple[Path, dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match="unknown frequency"):
        _resolved_paths(project[0], {"frequency": "hourly"})
