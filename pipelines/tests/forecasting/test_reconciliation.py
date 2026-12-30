"""Reconciliation: coherence, failure isolation, backtests, method selection, the contract."""

import logging
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml_pipelines.forecasting.config import RunConfig
from ml_pipelines.forecasting.hierarchy import tags_dict
from ml_pipelines.forecasting.pipelines.forecast import nodes as fc
from ml_pipelines.forecasting.pipelines.model_evaluation import nodes as ev
from ml_pipelines.forecasting.pipelines.reporting import nodes as rp
from ml_pipelines.forecasting.reconciliation import (
    METHOD_FACTORIES,
    balanced_insample,
    intervals_method_for,
    reconcile_champions,
)
from ml_pipelines.forecasting.schemas import contract_schema
from ml_pipelines.forecasting.selection import champion_frames, rank_available, selected_method

# `evaluated` is slow, and each worker that runs one of these tests would compute it again.
pytestmark = pytest.mark.xdist_group("reconciliation")

ALL_METHODS = list(METHOD_FACTORIES)


def coherence_error(frame: pd.DataFrame, s_df: pd.DataFrame, value: str = "yhat") -> float:
    wide = frame.pivot(index="ds", columns="unique_id", values=value)
    s = s_df.set_index("unique_id")
    return float(
        np.abs(wide[s.index].to_numpy() - wide[s.columns].to_numpy() @ s.to_numpy().T).max()
    )


@pytest.fixture(scope="module")
def evaluated(make_params_fn: Any, hierarchical_source_fn: Any) -> dict[str, Any]:
    """Backtests, leaderboards and forecasts for the small hierarchy (computed once)."""
    from ml_pipelines.forecasting.pipelines.data_ingestion import nodes as ingest

    params = make_params_fn(hierarchical=True)
    src = hierarchical_source_fn()
    bottom = src.target.merge(src.features, on=["unique_id", "ds"], how="left")
    history, tags, s_df = ingest.build_hierarchy(bottom, src.series_meta, params)
    future = ingest.build_future_features(
        history, src.features, src.series_meta, pd.DataFrame(), params
    )
    backtest, _, fitted = ev.run_backtests(history, params)
    board = ev.build_leaderboard(ev.compute_metrics(backtest, history, params), params)
    rec_bt, rec_fails = ev.reconcile_backtests(backtest, fitted, board, s_df, tags, params)
    rec_metrics = ev.compute_reconciliation_metrics(rec_bt, history, params)
    rec_board = ev.build_reconciliation_leaderboard(rec_metrics, params)
    raw, _, raw_fitted = fc.fit_and_forecast(history, future, params)
    return dict(
        params=params, history=history, tags=tags, S=s_df, backtest=backtest, fitted=fitted,
        board=board, rec_bt=rec_bt, rec_fails=rec_fails, rec_metrics=rec_metrics,
        rec_board=rec_board, raw=raw, raw_fitted=raw_fitted,
    )  # fmt: skip


def _champions(ev_: dict[str, Any], cutoff_index: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    fc_, fit = champion_frames(ev_["backtest"], ev_["fitted"], ev_["board"])
    cutoff = sorted(fc_["cutoff"].unique())[cutoff_index]
    return fc_[fc_["cutoff"] == cutoff], fit[fit["cutoff"] == cutoff]


@pytest.mark.parametrize("clip", [True, False], ids=["nonnegative", "unconstrained"])
def test_every_method_is_coherent(evaluated: dict[str, Any], clip: bool) -> None:
    params = {
        **evaluated["params"],
        "output": {**evaluated["params"]["output"], "clip_negative": clip},
    }
    run = RunConfig.from_params(params)
    window, fit = _champions(evaluated)
    rec, fails = reconcile_champions(
        window,
        fit,
        evaluated["S"],
        tags_dict(evaluated["tags"]),
        run.hierarchy,
        run.output,
        ALL_METHODS,
    )
    assert fails == []
    assert set(rec["reconciliation_method"]) == set(ALL_METHODS)
    for method, frame in rec.groupby("reconciliation_method"):
        assert coherence_error(frame, evaluated["S"]) < 1e-6, method
        if clip:
            assert (frame["yhat"] >= -1e-9).all(), method
        # quantiles/intervals ordered around the point forecast
        cols = ["lo_95", "lo_80", "q10", "yhat", "q90", "hi_80", "hi_95"]
        values = frame[cols].to_numpy()
        assert (np.diff(values, axis=1) >= -1e-9).all(), method
        np.testing.assert_allclose(frame["q50"], frame["yhat"])


def test_failing_method_is_isolated_and_intervals_fall_back(
    evaluated: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="ml_pipelines.forecasting.reconciliation")
    run = RunConfig.from_params(evaluated["params"])
    tags = tags_dict(evaluated["tags"])
    window, fit = _champions(evaluated)
    rec, fails = reconcile_champions(
        window, fit, evaluated["S"], tags, run.hierarchy, run.output, ["BottomUp", "TopDown"]
    )
    assert fails == [] and set(rec["reconciliation_method"]) == {"BottomUp", "TopDown"}
    assert "TopDown: using bootstrap intervals" in caplog.text  # its only interval method

    # without in-sample values MinTraceShrink (residuals) and TopDown's bootstrap intervals fail;
    # each failure is recorded and the other methods still run
    rec, fails = reconcile_champions(
        window, None, evaluated["S"], tags, run.hierarchy, run.output,
        ["BottomUp", "MinTraceShrink", "TopDown"],
    )  # fmt: skip
    assert [f["reconciliation_method"] for f in fails] == ["MinTraceShrink", "TopDown"]
    assert set(rec["reconciliation_method"]) == {"BottomUp"}
    none, all_fail = reconcile_champions(
        window, None, evaluated["S"], tags, run.hierarchy, run.output, ["MinTraceShrink"]
    )
    assert none.empty and len(all_fail) == 1


def test_reconciled_backtests_cover_every_window_and_method(evaluated: dict[str, Any]) -> None:
    rec = evaluated["rec_bt"]
    run = RunConfig.from_params(evaluated["params"])
    methods = {"none", *run.hierarchy.reconciliation}
    assert set(rec["reconciliation_method"]) == methods
    assert evaluated["rec_fails"].empty
    n_nodes = len(evaluated["S"])
    per_method = rec.groupby("reconciliation_method").size()
    assert (per_method == n_nodes * run.frequency.horizon * run.frequency.backtest.n_windows).all()
    assert rec["y"].notna().all()
    for (_method, _cutoff), frame in rec.groupby(["reconciliation_method", "cutoff"]):
        if _method != "none":
            assert coherence_error(frame, evaluated["S"]) < 1e-6
    # "none" rows are the per-node champions' base forecasts
    champs = evaluated["board"].query("is_champion").set_index("unique_id")["model"]
    none = rec[rec["reconciliation_method"] == "none"].drop_duplicates("unique_id")
    assert (none.set_index("unique_id")["model"] == champs.loc[none["unique_id"]]).all()


def test_reconciliation_leaderboard_per_level(evaluated: dict[str, Any]) -> None:
    board = evaluated["rec_board"]
    run = RunConfig.from_params(evaluated["params"])
    assert set(board["hier_level"]) == {"all", *run.hierarchy.level_names}
    assert (board.groupby("hier_level")["is_best"].sum() == 1).all()
    assert board["is_selected"].sum() == 1
    assert board.loc[board["is_selected"], "hier_level"].item() == "all"
    none = board[board["reconciliation_method"] == "none"]
    assert np.allclose(none["gain_vs_none"].fillna(0), 0)
    metrics = evaluated["rec_metrics"]
    assert set(metrics["window"]) == {1, 2}
    # "all" averages every node and window of every level
    all_none = board[(board["hier_level"] == "all") & (board["reconciliation_method"] == "none")]
    m = metrics.loc[metrics["reconciliation_method"] == "none", "mase"]
    assert all_none["mase"].item() == pytest.approx(m[np.isfinite(m)].mean())


def test_selection_level_picks_the_level(evaluated: dict[str, Any]) -> None:
    params = {
        **evaluated["params"],
        "hierarchy": {**evaluated["params"]["hierarchy"], "selection_level": "total"},
    }
    board = ev.build_reconciliation_leaderboard(evaluated["rec_metrics"], params)
    chosen = board[board["is_selected"]]
    assert chosen["hier_level"].item() == "total"
    best_total = board[(board["hier_level"] == "total")].sort_values("selection_score").iloc[0]
    assert selected_method(board) == best_total["reconciliation_method"]


def test_window_with_missing_node_is_not_reconciled(evaluated: dict[str, Any]) -> None:
    bt = evaluated["backtest"]
    first = bt["cutoff"].min()
    drop = (bt["unique_id"] == "total") & (bt["cutoff"] == first)
    rec, fails = ev.reconcile_backtests(
        bt[~drop], evaluated["fitted"], evaluated["board"], evaluated["S"], evaluated["tags"],
        evaluated["params"],
    )  # fmt: skip
    assert fails["error"].tolist() == ["missing nodes"]
    reconciled = rec[rec["reconciliation_method"] != "none"]
    assert first not in set(reconciled["cutoff"])


def test_disabled_hierarchy_returns_empty_frames(params: dict[str, Any]) -> None:
    rec, fails = ev.reconcile_backtests(
        pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), params
    )
    assert rec.empty and fails.empty
    assert ev.compute_reconciliation_metrics(rec, pd.DataFrame(), params).empty
    board = ev.build_reconciliation_leaderboard(pd.DataFrame(), params)
    assert board.empty and selected_method(board) == "none"


def test_forecasts_reconciled_with_selected_method(evaluated: dict[str, Any]) -> None:
    e = evaluated
    run = RunConfig.from_params(e["params"])
    rec_board = e["rec_board"].copy()
    rec_board["is_selected"] = (rec_board["hier_level"] == "all") & (
        rec_board["reconciliation_method"] == "MinTraceShrink"
    )
    rec = fc.reconcile_forecasts(
        e["raw"], e["raw_fitted"], e["board"], rec_board, e["S"], e["tags"], e["params"]
    )
    assert set(rec["reconciliation_method"]) == {"MinTraceShrink"}
    assert coherence_error(rec, e["S"]) < 1e-6

    out = fc.assemble_forecasts(e["raw"], rec, e["board"], e["history"], e["params"])
    contract_schema(run.output).validate(out)
    champ = out[out["is_champion"]]
    assert (champ["reconciliation_method"] == "MinTraceShrink").all()
    assert (champ["rank"] == 1).all()
    assert champ.groupby(["unique_id", "ds"]).size().eq(1).all()
    assert coherence_error(champ, e["S"]) < 1e-6
    base = out[out["reconciliation_method"] == "none"]
    assert not base["is_champion"].any()
    # reconciled rows are labelled with the node's champion model
    champ_models = e["board"].query("is_champion").set_index("unique_id")["model"]
    labels = champ.drop_duplicates("unique_id").set_index("unique_id")["model"]
    pd.testing.assert_series_equal(
        labels.sort_index(), champ_models.loc[labels.index].sort_index(), check_names=False
    )
    assert set(out["hier_level"]) == set(run.hierarchy.level_names)


def test_forecasts_not_reconciled_when_none_selected_or_method_fails(
    evaluated: dict[str, Any],
) -> None:
    e = evaluated
    board = e["rec_board"].copy()
    board["is_selected"] = (board["hier_level"] == "all") & (
        board["reconciliation_method"] == "none"
    )
    assert fc.reconcile_forecasts(
        e["raw"], e["raw_fitted"], e["board"], board, e["S"], e["tags"], e["params"]
    ).empty
    board["is_selected"] = (board["hier_level"] == "all") & (
        board["reconciliation_method"] == "MinTraceShrink"
    )
    no_fit = e["raw_fitted"].iloc[0:0]  # MinTraceShrink can't run without residuals
    assert fc.reconcile_forecasts(
        e["raw"], no_fit, e["board"], board, e["S"], e["tags"], e["params"]
    ).empty
    missing = e["raw"][e["raw"]["unique_id"] != "total"]
    assert fc.reconcile_forecasts(
        missing, e["raw_fitted"], e["board"], board, e["S"], e["tags"], e["params"]
    ).empty


def test_reconciliation_reporting(evaluated: dict[str, Any]) -> None:
    e = evaluated
    run = RunConfig.from_params(e["params"])
    summary = rp.build_reconciliation_summary(e["rec_board"], e["params"])
    assert summary["hier_level"].tolist() == ["all", *run.hierarchy.level_names]
    assert summary["selected_method"].nunique() == 1
    assert summary["selected_method"].iloc[0] == selected_method(e["rec_board"])
    best = e["rec_board"].query("is_best").set_index("hier_level")["reconciliation_method"]
    assert (summary.set_index("hier_level")["best_method"] == best.loc[summary["hier_level"]]).all()

    rec = fc.reconcile_forecasts(
        e["raw"], e["raw_fitted"], e["board"], e["rec_board"], e["S"], e["tags"], e["params"]
    )
    forecasts = fc.assemble_forecasts(e["raw"], rec, e["board"], e["history"], e["params"])
    figs = rp.plot_forecasts(e["history"], forecasts, e["params"])
    assert len(figs) == 1 + 2 + 2 + 2 + 2  # 2 per level (total has a single node)
    assert any(name.startswith("total__") for name in figs)

    leaderboard = e["board"]
    diag = pd.DataFrame({"unique_id": leaderboard["unique_id"].unique(), "hier_level": "x"})
    series_summary = rp.build_summary(diag, leaderboard, e["params"])
    metrics = rp.headline_metrics(series_summary, leaderboard, summary, e["params"])
    assert "reconciliation_selected_gain_vs_none" in metrics
    assert any(k.startswith("reconciliation_best_gain_vs_none__") for k in metrics)


def test_intervals_method_is_chosen_statically(hier_params: dict[str, Any]) -> None:
    run = RunConfig.from_params(hier_params)
    assert intervals_method_for("TopDown", run.hierarchy, nonnegative=False) == "bootstrap"
    assert intervals_method_for("MinTraceShrink", run.hierarchy, nonnegative=True) == "normality"
    boot = run.hierarchy.model_copy(update={"intervals_method": "bootstrap"})
    assert intervals_method_for("MinTraceShrink", boot, nonnegative=False) == "bootstrap"
    assert intervals_method_for("BottomUp", boot, nonnegative=True) == "bootstrap"


def _mixed_board(evaluated: dict[str, Any]) -> pd.DataFrame:
    """Force champions from both backends: LightGBM (lags) on half the nodes, Naive elsewhere."""
    board = evaluated["board"].copy()
    ids = sorted(board["unique_id"].unique())
    board["rank"] = board["rank"] + 1
    board.loc[(board["model"] == "lgbm_global") & board["unique_id"].isin(ids[::2]), "rank"] = 1
    board.loc[(board["model"] == "naive") & board["unique_id"].isin(ids[1::2]), "rank"] = 1
    return board


@pytest.mark.parametrize("intervals", ["normality", "bootstrap"])
def test_champions_from_different_backends(evaluated: dict[str, Any], intervals: str) -> None:
    """mlforecast (no fitted values for the first lags) + statsforecast (Naive: none for the
    first period) champions: the in-sample frame is balanced and every method still runs."""
    e = evaluated
    fc_, fit = champion_frames(e["backtest"], e["fitted"], _mixed_board(e))
    assert set(fc_["model"]) == {"lgbm_global", "naive"}
    cutoff = fc_["cutoff"].min()
    window, wfit = fc_[fc_["cutoff"] == cutoff], fit[fit["cutoff"] == cutoff]
    assert wfit.groupby("model")["ds"].min().nunique() == 2  # unbalanced as produced

    balanced = balanced_insample(wfit, e["S"]["unique_id"].tolist())
    assert balanced is not None
    per_node = balanced.groupby("unique_id")["ds"].agg(["min", "max", "count"])
    assert per_node.nunique().eq(1).all()  # same timestamps for every node
    assert np.isfinite(balanced[["y", "champion"]].to_numpy()).all()
    assert len(per_node) == len(e["S"])

    params = {
        **e["params"],
        "hierarchy": {**e["params"]["hierarchy"], "intervals_method": intervals},
    }
    run = RunConfig.from_params(params)
    rec, fails = reconcile_champions(
        window, wfit, e["S"], tags_dict(e["tags"]), run.hierarchy, run.output, ALL_METHODS
    )
    assert fails == []
    for _method, frame in rec.groupby("reconciliation_method"):
        assert coherence_error(frame, e["S"]) < 1e-6
        assert frame[["yhat", "lo_80", "hi_95"]].notna().all().all()


def test_balanced_insample_none_when_nothing_shared() -> None:
    fitted = pd.DataFrame(
        {
            "unique_id": ["a", "b"],
            "ds": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "y": [1.0, 2.0],
            "yhat": [1.0, 2.0],
        }
    )
    assert balanced_insample(fitted, ["a", "b"]) is None


def test_methods_are_compared_on_the_same_windows(evaluated: dict[str, Any]) -> None:
    """A method that failed in one window is excluded from selection; a skipped window is
    dropped for `none` too."""
    e = evaluated
    metrics = e["rec_metrics"]
    first = metrics["cutoff"].min()
    # MinTraceOLS "failed" in the first window: it is excluded, the others keep both windows
    failed = metrics[
        ~((metrics["reconciliation_method"] == "MinTraceOLS") & (metrics["cutoff"] == first))
    ]
    comparable, excluded = ev.comparable_windows(failed)
    assert excluded == ["MinTraceOLS"]
    assert set(comparable["cutoff"]) == set(metrics["cutoff"])
    board = ev.build_reconciliation_leaderboard(failed, e["params"])
    assert "MinTraceOLS" not in set(board["reconciliation_method"])

    # the first window was skipped for every method (missing node): `none` drops it too
    skipped = metrics[(metrics["reconciliation_method"] == "none") | (metrics["cutoff"] != first)]
    comparable, excluded = ev.comparable_windows(skipped)
    assert excluded == [] and first not in set(comparable["cutoff"])
    board = ev.build_reconciliation_leaderboard(skipped, e["params"])
    none_all = board[(board["hier_level"] == "all") & (board["reconciliation_method"] == "none")]
    m = metrics[(metrics["reconciliation_method"] == "none") & (metrics["cutoff"] != first)]["mase"]
    assert none_all["mase"].item() == pytest.approx(m[np.isfinite(m)].mean())

    # nothing reconciled at all: empty board, forecasts stay unreconciled
    only_none = metrics[metrics["reconciliation_method"] == "none"]
    assert selected_method(ev.build_reconciliation_leaderboard(only_none, e["params"])) == "none"


def test_rank_one_is_not_unique_but_is_champion_is(evaluated: dict[str, Any]) -> None:
    """Contract 2.0: reconciled rows share rank 1 with the base champion; `is_champion` is the
    selector (one row per series and timestamp)."""
    e = evaluated
    board = e["rec_board"].copy()
    board["is_selected"] = (board["hier_level"] == "all") & (
        board["reconciliation_method"] == "BottomUp"
    )
    rec = fc.reconcile_forecasts(
        e["raw"], e["raw_fitted"], e["board"], board, e["S"], e["tags"], e["params"]
    )
    out = fc.assemble_forecasts(e["raw"], rec, e["board"], e["history"], e["params"])
    assert (out["contract_version"] == "2.0").all()
    assert out[out["rank"] == 1].groupby(["unique_id", "ds"]).size().eq(2).all()
    assert out[out["is_champion"]].groupby(["unique_id", "ds"]).size().eq(1).all()
    assert rank_available(e["raw"][["unique_id", "model"]], e["board"])["rank"].min() == 1
