from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml_pipelines.forecasting.selection import select_champions


def _metrics(rows: list[tuple[Any, ...]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["unique_id", "model", "mase", "wape", "bias"]).assign(
        hier_level="bottom", cutoff=pd.Timestamp("2024-01-01")
    )


def test_champion_is_lowest_primary_metric() -> None:
    board = select_champions(
        _metrics([("a", "m1", 0.9, 0.2, 0), ("a", "m2", 0.7, 0.3, 0)]), "mase", "wape"
    )
    champ = board[board["is_champion"]].iloc[0]
    assert champ["model"] == "m2" and champ["rank"] == 1
    assert champ["selection_metric"] == "mase"
    assert board["rank"].tolist() == [1, 2]


def test_tie_breaker_breaks_ties() -> None:
    board = select_champions(
        _metrics([("a", "m1", 0.7, 0.3, 0), ("a", "m2", 0.7, 0.2, 0)]), "mase", "wape"
    )
    assert board.loc[board["is_champion"], "model"].item() == "m2"


def test_fallback_to_tie_breaker_when_primary_undefined() -> None:
    rows = [
        ("flat", "m1", np.inf, 0.5, 0),  # MASE undefined (zero naive error)
        ("flat", "m2", np.inf, 0.1, 0),
        ("ok", "m1", 0.5, 0.9, 0),
        ("ok", "m2", 0.6, 0.1, 0),
    ]
    board = select_champions(_metrics(rows), "mase", "wape")
    champs = board[board["is_champion"]].set_index("unique_id")
    assert champs.loc["flat", "model"] == "m2"
    assert champs.loc["flat", "selection_metric"] == "wape"
    assert champs.loc["ok", "model"] == "m1"
    assert champs.loc["ok", "selection_metric"] == "mase"


def test_partial_nan_primary_falls_back_for_the_whole_series() -> None:
    rows = [("a", "m1", np.nan, 0.5, 0), ("a", "m2", 0.4, 0.6, 0)]
    board = select_champions(_metrics(rows), "mase", "wape")
    assert set(board["selection_metric"]) == {"wape"}
    assert board.loc[board["is_champion"], "model"].item() == "m1"


def test_metrics_are_averaged_over_windows() -> None:
    rows = [("a", "m1", 0.2, 0.1, 0), ("a", "m1", 1.0, 0.1, 0), ("a", "m2", 0.5, 0.1, 0)]
    m = _metrics(rows)
    m.loc[1, "cutoff"] = pd.Timestamp("2024-02-01")
    board = select_champions(m, "mase", "wape").set_index("model")
    assert board.loc["m1", "mase"] == pytest.approx(0.6)
    assert board.loc["m1", "n_windows"] == 2
    assert board.loc["m2", "is_champion"]


def test_abs_min_metric_ranks_by_absolute_value() -> None:
    rows = [("a", "m1", 1, 1, -0.1), ("a", "m2", 1, 1, 0.5)]
    board = select_champions(_metrics(rows), "bias", "wape")
    assert board.loc[board["is_champion"], "model"].item() == "m1"


def test_informational_metric_cannot_rank() -> None:
    m = _metrics([("a", "m1", 1, 1, 0)]).assign(coverage_80=0.8)
    with pytest.raises(ValueError, match="informational"):
        select_champions(m, "coverage", "wape")


# ------------------------------------------------------------------- reconciliation methods
def _method_metrics() -> pd.DataFrame:
    rows = []
    for level, ids in {"total": ["t"], "bottom": ["a", "b"]}.items():
        for method, mase in {"none": 1.0, "BottomUp": 0.9, "MinTraceOLS": 0.8}.items():
            for uid in ids:
                for window in (1, 2):
                    shift = 0.3 if (level == "total" and method == "BottomUp") else 0.0
                    rows.append(
                        {"unique_id": uid, "hier_level": level, "reconciliation_method": method,
                         "window": window, "mase": mase - shift, "wape": mase / 2}
                    )  # fmt: skip
    return pd.DataFrame(rows)


def test_rank_reconciliation_methods_per_level_and_all() -> None:
    from ml_pipelines.forecasting.selection import rank_reconciliation_methods, selected_method

    board = rank_reconciliation_methods(_method_metrics(), "mase", "wape", "all")
    best = board[board["is_best"]].set_index("hier_level")["reconciliation_method"]
    assert best.to_dict() == {"all": "MinTraceOLS", "bottom": "MinTraceOLS", "total": "BottomUp"}
    total = board[board["hier_level"] == "total"].set_index("reconciliation_method")
    assert total.loc["BottomUp", "gain_vs_none"] == pytest.approx(1 - 0.6 / 1.0)
    assert total.loc["none", "gain_vs_none"] == 0.0
    assert board.groupby("hier_level")["n_series"].max().to_dict() == {
        "all": 3, "bottom": 2, "total": 1
    }  # fmt: skip
    assert selected_method(board) == "MinTraceOLS"
    by_total = rank_reconciliation_methods(_method_metrics(), "mase", "wape", "total")
    assert selected_method(by_total) == "BottomUp"


def test_rank_reconciliation_methods_fallback_metric() -> None:
    from ml_pipelines.forecasting.selection import rank_reconciliation_methods

    metrics = _method_metrics()
    metrics.loc[metrics["hier_level"] == "bottom", "mase"] = np.inf  # undefined at bottom
    board = rank_reconciliation_methods(metrics, "mase", "wape", "all")
    bottom = board[board["hier_level"] == "bottom"]
    assert set(bottom["selection_metric"]) == {"wape"}
    assert (board.loc[board["hier_level"] == "total", "selection_metric"] == "mase").all()


def test_rank_available_promotes_and_appends_unranked() -> None:
    from ml_pipelines.forecasting.selection import rank_available

    pairs = pd.DataFrame({"unique_id": ["a"] * 3, "model": ["m2", "m3", "x"]})
    board = pd.DataFrame({"unique_id": ["a"] * 3, "model": ["m1", "m2", "m3"], "rank": [1, 2, 3]})
    out = rank_available(pairs, board).set_index("model")
    assert out["rank"].to_dict() == {"m2": 1, "m3": 2, "x": 3}
    assert out["backtest_rank"].to_dict() == {
        "m2": 2,
        "m3": 3,
        "x": pytest.approx(np.nan, nan_ok=True),
    }
