from typing import Any

import numpy as np
import pandas as pd
import pytest

from forecasting.selection import select_champions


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
