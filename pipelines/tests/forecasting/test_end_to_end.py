"""`kedro run` end to end on synthetic data (offline): flat and hierarchical, daily and monthly
(rolled up from daily), with and without features."""

import shutil
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import pytest
import yaml
from kedro.framework.session import KedroSession
from kedro.framework.startup import bootstrap_project

from ml_pipelines.forecasting.config import RunConfig
from ml_pipelines.forecasting.schemas import contract_schema

PROJECT = Path(__file__).resolve().parents[2]


def _write_project(tmp_path: Path, params: dict[str, Any]) -> None:
    """A throwaway copy of the project config with a small, fast parameter override."""
    shutil.copytree(PROJECT / "conf" / "base", tmp_path / "conf" / "base")
    (tmp_path / "conf" / "local").mkdir()
    shutil.copy(PROJECT / "pyproject.toml", tmp_path / "pyproject.toml")
    (tmp_path / "src").mkdir()  # bootstrap_project wants it; the package itself is installed
    keys = ("models", "frequencies", "datasets", "compute", "reporting", "hierarchy")
    overrides = {k: params[k] for k in keys}
    (tmp_path / "conf" / "local" / "parameters.yml").write_text(yaml.safe_dump(overrides))
    # absolute tracking URI: MLflow caches stores per URI string, so a relative one would be
    # shared between tests in the same process
    mlflow_conf = yaml.safe_load((PROJECT / "conf" / "base" / "mlflow.yml").read_text())
    mlflow_conf["server"]["mlflow_tracking_uri"] = f"sqlite:///{tmp_path / 'mlflow.db'}"
    (tmp_path / "conf" / "local" / "mlflow.yml").write_text(yaml.safe_dump(mlflow_conf))


@pytest.fixture
def project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_params_fn: Any
) -> tuple[Path, dict[str, Any]]:
    params = make_params_fn()
    _write_project(tmp_path, params)
    monkeypatch.chdir(tmp_path)
    return tmp_path, params


CASES = {
    # name: (hierarchical, runtime params)
    "daily-hierarchy-features": (True, {"use_features": True}),
    "daily-flat-univariate": (False, {"use_features": False}),
    "monthly-hierarchy-features": (True, {"use_features": True, "frequency": "monthly"}),
}


def _coherence_error(forecasts: pd.DataFrame, s_matrix: pd.DataFrame) -> float:
    champ = forecasts[forecasts["is_champion"]]
    wide = champ.pivot(index="ds", columns="unique_id", values="yhat")
    s = s_matrix.set_index("unique_id")
    return float(
        np.abs(wide[s.index].to_numpy() - wide[s.columns].to_numpy() @ s.to_numpy().T).max()
    )


@pytest.mark.parametrize("case", list(CASES))
def test_kedro_run_end_to_end(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_params_fn: Any
) -> None:
    hierarchical, runtime = CASES[case]
    params = make_params_fn(hierarchical=hierarchical)
    _write_project(tmp_path, params)
    monkeypatch.chdir(tmp_path)
    bootstrap_project(tmp_path)
    with KedroSession.create(project_path=tmp_path, runtime_params=runtime) as session:
        session.run()
    assert mlflow.active_run() is None  # the run is closed after the session

    run = RunConfig.from_params({**params, **runtime})
    part = f"synthetic/{run.frequency.name}/{run.features_tag}"
    out = tmp_path / "data" / "07_model_output" / part
    forecasts = pd.read_parquet(out / "forecasts.parquet")
    contract_schema(run.output).validate(forecasts)
    n_series = forecasts["unique_id"].nunique()
    assert n_series == (11 if hierarchical else 6)
    assert forecasts["is_champion"].sum() == n_series * run.frequency.horizon
    if run.frequency.name == "monthly":
        assert (forecasts["ds"].dt.day == 1).all()

    reporting = tmp_path / "data" / "08_reporting" / part
    assert (reporting / "summary.parquet").exists()
    n_plots = 2 + 1 + 2 + 2 + 2 if hierarchical else 2  # 2 per level (total has 1 node)
    assert len(list((reporting / "forecasts").glob("*.png"))) == n_plots
    assert len(list((reporting / "diagnostics").glob("*.png"))) == 3
    assert list((reporting / "backtests").glob("*.png"))  # historical actual-vs-forecast plots

    board = pd.read_parquet(out / "reconciliation_leaderboard.parquet")
    if hierarchical:
        assert set(forecasts["hier_level"]) == set(run.hierarchy.level_names)
        assert {"none", "BottomUp", "MinTraceOLS"} <= set(board["reconciliation_method"])
        assert board["is_selected"].sum() == 1
        s_matrix = pd.read_parquet(
            tmp_path / "data" / "03_primary" / part / "summing_matrix.parquet"
        )
        chosen = forecasts.loc[forecasts["is_champion"], "reconciliation_method"].unique()
        assert len(chosen) == 1
        if chosen[0] != "none":
            assert _coherence_error(forecasts, s_matrix) < 1e-6
    else:
        assert board.empty
        assert (forecasts["reconciliation_method"] == "none").all()

    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    runs = mlflow.search_runs(experiment_names=["forecasting"])
    assert len(runs) == 1
    tags = runs.iloc[0]
    assert tags["tags.dataset"] == "synthetic"
    assert tags["tags.frequency"] == run.frequency.name
    assert tags["tags.use_features"] == str(run.has_features).lower()
    assert tags["tags.hierarchy_enabled"] == str(hierarchical).lower()
    assert "metrics.headline_metrics.champion_mean_mase" in runs.columns
    artifacts = {a.path for a in mlflow.MlflowClient().list_artifacts(tags["run_id"], "reports")}
    assert {"reports/leaderboard.parquet", "reports/summary.parquet"} <= artifacts
    if hierarchical:
        assert {
            "reports/reconciliation_leaderboard.parquet",
            "reports/reconciliation_summary.parquet",
        } <= artifacts
        assert "metrics.headline_metrics.reconciliation_selected_gain_vs_none" in runs.columns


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
    assert paths["raw"] == "data/01_raw/synthetic/daily/target.parquet"
    assert paths["history"] == "data/03_primary/synthetic/daily/features/history.parquet"


def test_catalog_partition_follows_runtime_params(project: tuple[Path, dict[str, Any]]) -> None:
    paths = _resolved_paths(project[0], {"dataset": "m5", "use_features": False})
    assert paths["raw"] == "data/01_raw/m5/daily/target.parquet"
    assert paths["history"] == "data/03_primary/m5/daily/univariate/history.parquet"


def test_raw_frames_are_partitioned_by_frequency(project: tuple[Path, dict[str, Any]]) -> None:
    """Daily and monthly runs prepare different raw frames (overrides, horizon), so a monthly
    run must not overwrite what SKIP_PREP reuses for daily."""
    daily = _resolved_paths(project[0], {"dataset": "m5"})
    monthly = _resolved_paths(project[0], {"dataset": "m5", "frequency": "monthly"})
    assert monthly["raw"] == "data/01_raw/m5/monthly/target.parquet" != daily["raw"]


def test_catalog_partition_follows_parameter_files(project: tuple[Path, dict[str, Any]]) -> None:
    """Changing the selectors in a parameters file (not --params) moves the outputs too."""
    _local_params(project[0], dataset="m5", use_features=False)
    paths = _resolved_paths(project[0])
    assert paths["raw"] == "data/01_raw/m5/daily/target.parquet"
    assert paths["history"] == "data/03_primary/m5/daily/univariate/history.parquet"


def test_dataset_without_features_is_univariate(project: tuple[Path, dict[str, Any]]) -> None:
    """use_features=true on a dataset that declares no features is a univariate run."""
    _local_params(project[0], features={"synthetic": []})
    paths = _resolved_paths(project[0], {"use_features": True})
    assert paths["history"] == "data/03_primary/synthetic/daily/univariate/history.parquet"


def test_invalid_parameters_fail_before_any_node(project: tuple[Path, dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match="unknown frequency"):
        _resolved_paths(project[0], {"frequency": "hourly"})


def test_hierarchy_flag_from_runtime_params(project: tuple[Path, dict[str, Any]]) -> None:
    """`--params hierarchy.enabled=true` (what the make targets pass) merges into the hierarchy
    config instead of replacing it."""
    bootstrap_project(project[0])
    runtime = {"hierarchy": {"enabled": True}}
    with KedroSession.create(project_path=project[0], runtime_params=runtime) as session:
        assert isinstance(session, KedroSession)
        params = session.load_context().params
    run = RunConfig.from_params(params)
    assert run.hierarchy.enabled
    assert run.hierarchy.level_names[0] == "total" and len(run.hierarchy.levels) == 5
