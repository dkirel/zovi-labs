"""model_evaluation, forecasting and reporting nodes."""

from typing import Any

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from ml_pipelines.forecasting.config import RunConfig
from ml_pipelines.forecasting.pipelines.forecast import nodes as fc
from ml_pipelines.forecasting.pipelines.model_evaluation import nodes as ev
from ml_pipelines.forecasting.pipelines.reporting import nodes as rp
from ml_pipelines.forecasting.schemas import contract_schema


@pytest.fixture(params=[True, False], ids=["features", "univariate"])
def node_params(request: pytest.FixtureRequest, make_params_fn: Any) -> dict[str, Any]:
    return make_params_fn(use_features=request.param)


@pytest.fixture
def evaluated(node_params: dict[str, Any], history: pd.DataFrame) -> dict[str, pd.DataFrame]:
    backtest, failures, fitted = ev.run_backtests(history, node_params)
    assert fitted.empty  # in-sample values are only kept for hierarchical runs
    metrics = ev.compute_metrics(backtest, history, node_params)
    board = ev.build_leaderboard(metrics, node_params)
    return {"backtest": backtest, "failures": failures, "metrics": metrics, "board": board}


def test_run_backtests_and_metrics(
    node_params: dict[str, Any], history: pd.DataFrame, evaluated: dict[str, pd.DataFrame]
) -> None:
    run = RunConfig.from_params(node_params)
    n_series = history["unique_id"].nunique()
    n_models = len(run.active_models)
    bt = evaluated["backtest"]
    assert len(bt) == n_series * n_models * 7 * 2
    assert (bt["hier_level"] == "bottom").all()
    assert evaluated["failures"].empty

    metrics = evaluated["metrics"]
    assert len(metrics) == n_series * n_models * 2  # series × model × window
    assert set(metrics["window"]) == {1, 2}
    for col in ["mae", "rmse", "smape", "wape", "mase", "bias", "coverage_80", "pinball"]:
        assert col in metrics.columns


def test_leaderboard_one_champion_per_series(evaluated: dict[str, pd.DataFrame]) -> None:
    board = evaluated["board"]
    champs = board[board["is_champion"]]
    assert champs["unique_id"].is_unique
    assert len(champs) == board["unique_id"].nunique()
    assert set(board["selection_metric"]) <= {"mase", "wape"}
    assert (board.groupby("unique_id")["rank"].min() == 1).all()


def test_forecast_contract(
    node_params: dict[str, Any],
    history: pd.DataFrame,
    future_features: pd.DataFrame,
    evaluated: dict[str, pd.DataFrame],
) -> None:
    run = RunConfig.from_params(node_params)
    raw, failures, fitted = fc.fit_and_forecast(history, future_features, node_params)
    assert failures.empty and fitted.empty
    none = fc.reconcile_forecasts(
        raw, fitted, evaluated["board"], pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), node_params
    )
    assert none.empty  # flat run: nothing to reconcile
    out = fc.assemble_forecasts(raw, none, evaluated["board"], history, node_params)
    contract_schema(run.output).validate(out)
    assert (out.groupby("unique_id")["is_champion"].sum() == 7).all()  # one model × 7 steps
    assert (out["reconciliation_method"] == "none").all()
    assert (out["hier_level"] == "bottom").all()
    assert (
        out["forecast_origin"] == out["unique_id"].map(history.groupby("unique_id")["ds"].max())
    ).all()
    champs = out[out["is_champion"]].groupby("unique_id")["model"].first()
    board_champs = evaluated["board"].query("is_champion").set_index("unique_id")["model"]
    pd.testing.assert_series_equal(
        champs.sort_index(), board_champs.sort_index(), check_names=False
    )


def test_assemble_promotes_next_model_when_champion_missing(
    params: dict[str, Any],
    history: pd.DataFrame,
    future_features: pd.DataFrame,
) -> None:
    raw, _, _ = fc.fit_and_forecast(history, future_features, params)
    uid = history["unique_id"].iloc[0]
    board = pd.DataFrame(
        {"unique_id": uid, "model": ["ghost", "naive", "seasonal_naive"], "rank": [1, 2, 3]}
    )
    out = fc.assemble_forecasts(raw, raw.iloc[0:0], board, history, params)
    series = out[out["unique_id"] == uid]
    assert series.loc[series["is_champion"], "model"].unique().tolist() == ["naive"]
    ranks = series.drop_duplicates("model").set_index("model")["rank"]
    assert ranks["naive"] == 1 and ranks["seasonal_naive"] == 2
    assert ranks.min() == 1 and ranks.is_unique


def test_reporting_nodes(
    node_params: dict[str, Any],
    history: pd.DataFrame,
    future_features: pd.DataFrame,
    evaluated: dict[str, pd.DataFrame],
) -> None:
    from ml_pipelines.forecasting.pipelines.diagnostics import nodes as dg

    report = pd.DataFrame({"unique_id": history["unique_id"].unique(), "leading_zeros_trimmed": 0})
    diag = dg.compute_series_diagnostics(history, report, node_params)
    diag = dg.recommend_models(
        diag, pd.DataFrame(columns=["unique_id", "correlation"]), node_params
    )
    summary = rp.build_summary(diag, evaluated["board"], node_params)
    assert summary["unique_id"].is_unique
    for col in ["sbc_class", "champion_model", "selection_metric", "champion_mase",
                "seasonal_naive_mase", "mase_gain_vs_seasonal_naive"]:  # fmt: skip
        assert col in summary.columns

    rec_summary = rp.build_reconciliation_summary(pd.DataFrame(), node_params)
    assert rec_summary.empty
    metrics = rp.headline_metrics(summary, evaluated["board"], rec_summary, node_params)
    assert metrics["n_series"] == {"value": float(len(summary)), "step": 0}
    assert "champion_mean_mase" in metrics

    raw, _, _ = fc.fit_and_forecast(history, future_features, node_params)
    forecasts = fc.assemble_forecasts(raw, raw.iloc[0:0], evaluated["board"], history, node_params)
    figs = rp.plot_forecasts(history, forecasts, node_params)
    assert len(figs) == 2 and all(isinstance(f, Figure) for f in figs.values())
    backtest_figs = rp.plot_backtest_forecasts(
        history,
        evaluated["backtest"],
        evaluated["board"],
        pd.DataFrame(),
        pd.DataFrame(),
        node_params,
    )
    assert len(backtest_figs) == 2 and all(isinstance(f, Figure) for f in backtest_figs.values())
    for figure in backtest_figs.values():
        assert len(figure.axes[0].lines) == 5  # actuals, two forecasts, and two cutoff markers
        assert len(figure.axes[0].collections) == 2  # actual values in each forecast window
        assert figure.axes[0].get_ylabel() == "y"

    trimmed = rp.plot_backtest_forecasts(
        history,
        evaluated["backtest"],
        evaluated["board"],
        pd.DataFrame(),
        pd.DataFrame(),
        {**node_params, "reporting": {"history_tail": 2, "plot_sample_size": 2}},
    )
    xdata = np.asarray(next(iter(trimmed.values())).axes[0].lines[0].get_xdata())
    assert len(xdata) < 120

    combined = rp.combine_failures(evaluated["failures"], pd.DataFrame(
        [{"unique_id": "a", "model": "m", "stage": "forecast", "error": "x"}]
    ))  # fmt: skip
    assert len(combined) == 1
