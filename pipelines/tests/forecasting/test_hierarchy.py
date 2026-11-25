"""Hierarchy aggregation: every aggregate equals the sum of its children, ids and tags."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml_pipelines.forecasting.config import FeatureSpec, HierarchyConfig, RunConfig
from ml_pipelines.forecasting.hierarchy import aggregate_hierarchy, tags_dict


def _bottom(source: Any) -> pd.DataFrame:
    return source.target.merge(source.features, on=["unique_id", "ds"], how="left")


def _wide(frame: pd.DataFrame, col: str = "y") -> pd.DataFrame:
    return frame.pivot(index="ds", columns="unique_id", values=col).fillna(0.0)


def test_aggregates_equal_sum_of_children(hier_data: dict[str, Any]) -> None:
    history, s_df = hier_data["history"], hier_data["S"]
    wide = _wide(history)
    s = s_df.set_index("unique_id")
    np.testing.assert_allclose(
        wide[s.index].to_numpy(), wide[s.columns].to_numpy() @ s.to_numpy().T
    )
    # spot checks against a plain groupby
    total = history[history["hier_level"].str.count("/") == 3].groupby("ds")["y"].sum()
    np.testing.assert_allclose(wide["total"].to_numpy(), total.to_numpy())
    s1 = history[history["unique_id"].str.startswith("S1/S1_1/D1/")].groupby("ds")["y"].sum()
    np.testing.assert_allclose(wide["S1/S1_1/D1"].to_numpy(), s1.to_numpy())


def test_ids_tags_and_summing_matrix(hier_data: dict[str, Any], hier_source: Any) -> None:
    tags, s_df = hier_data["tags"], hier_data["S"]
    assert set(s_df.columns[1:]) == set(hier_source.series_meta["unique_id"])  # bottom ids kept
    assert {"total", "S1", "S2", "S1/S1_1", "S2/S2_1/D1"} <= set(tags["unique_id"])
    assert s_df.set_index("unique_id").loc["total"].eq(1.0).all()
    tag_map = tags_dict(tags)
    assert list(tag_map) == [
        "total",
        "state_id",
        "state_id/store_id",
        "state_id/store_id/dept_id",
        "state_id/store_id/dept_id/item_id",
    ]
    assert list(tag_map["state_id"]) == ["S1", "S2"]
    assert all(isinstance(c, str) for c in s_df.columns)


def test_features_roll_up_with_their_agg(hier_source: Any, hier_params: dict[str, Any]) -> None:
    run = RunConfig.from_params(hier_params)
    feats = [FeatureSpec(name="promo", agg="max")]
    out, _, _ = aggregate_hierarchy(
        _bottom(hier_source), hier_source.series_meta, run.hierarchy, feats
    )
    bottom = _bottom(hier_source)
    expected = bottom.groupby("ds")["promo"].max()
    got = out[out["unique_id"] == "total"].set_index("ds")["promo"]
    pd.testing.assert_series_equal(got, expected, check_names=False)
    summed, _, _ = aggregate_hierarchy(
        bottom, hier_source.series_meta, run.hierarchy, [FeatureSpec(name="promo", agg="sum")]
    )
    got_sum = summed[summed["unique_id"] == "total"].set_index("ds")["promo"]
    pd.testing.assert_series_equal(got_sum, bottom.groupby("ds")["promo"].sum(), check_names=False)


def test_without_target_aggregates_features_only(
    hier_source: Any, hier_params: dict[str, Any]
) -> None:
    run = RunConfig.from_params(hier_params)
    feats = hier_source.features
    out, _, _ = aggregate_hierarchy(
        feats, hier_source.series_meta, run.hierarchy, run.features, with_target=False
    )
    assert "y" not in out.columns
    assert out["unique_id"].nunique() == 11


def test_grouped_hierarchy() -> None:
    """Grouped structure (geography x purpose, like Tourism): every grouping is a level."""
    meta = pd.DataFrame(
        {
            "unique_id": ["A/AA/Hol", "A/AA/Bus", "A/AB/Hol", "B/BA/Hol"],
            "state": ["A", "A", "A", "B"],
            "zone": ["AA", "AA", "AB", "BA"],
            "purpose": ["Hol", "Bus", "Hol", "Hol"],
        }
    )
    ds = pd.date_range("2020-01-01", periods=3, freq="MS")
    bottom = pd.DataFrame(
        {"unique_id": np.repeat(meta["unique_id"], 3), "ds": np.tile(ds, 4), "y": np.arange(12.0)}
    )
    hierarchy = HierarchyConfig(
        enabled=True,
        levels=[
            ["total"],
            ["state"],
            ["purpose"],
            ["state", "purpose"],
            ["state", "zone", "purpose"],
        ],
    )
    out, s_df, tags = aggregate_hierarchy(bottom, meta, hierarchy)
    assert set(tags.loc[tags["hier_level"] == "purpose", "unique_id"]) == {"Hol", "Bus"}
    assert set(tags.loc[tags["hier_level"] == "state/purpose", "unique_id"]) == {
        "A/Hol",
        "A/Bus",
        "B/Hol",
    }
    wide = _wide(out)
    hol = bottom[bottom["unique_id"].str.endswith("Hol")].groupby("ds")["y"].sum()
    np.testing.assert_allclose(wide["Hol"].to_numpy(), hol.to_numpy())
    assert len(s_df) == 1 + 2 + 2 + 3 + 4


def test_metadata_errors(hier_source: Any, hier_params: dict[str, Any]) -> None:
    run = RunConfig.from_params(hier_params)
    bottom = _bottom(hier_source)
    with pytest.raises(ValueError, match="no hierarchy column"):
        aggregate_hierarchy(bottom, hier_source.series_meta.drop(columns="dept_id"), run.hierarchy)
    bad = hier_source.series_meta.copy()
    bad.loc[0, "unique_id"] = "renamed"
    with pytest.raises(ValueError, match="joined with '/'"):
        aggregate_hierarchy(bottom, bad, run.hierarchy)
    extra = pd.concat([bottom, bottom.head(1).assign(unique_id="X/X/X/X")])
    with pytest.raises(ValueError, match="no hierarchy metadata"):
        aggregate_hierarchy(extra, hier_source.series_meta, run.hierarchy)


def test_short_bottom_series_still_aggregate_coherently(
    hier_source: Any, hier_params: dict[str, Any]
) -> None:
    """A series that launched later only contributes from its first observation."""
    run = RunConfig.from_params(hier_params)
    bottom = _bottom(hier_source)
    late = bottom["unique_id"].unique()[0]
    bottom = bottom[
        (bottom["unique_id"] != late) | (bottom["ds"] >= bottom["ds"].min() + pd.Timedelta(days=20))
    ]
    out, s_df, _ = aggregate_hierarchy(bottom, hier_source.series_meta, run.hierarchy)
    wide = _wide(out)
    s = s_df.set_index("unique_id")
    np.testing.assert_allclose(
        wide[s.index].to_numpy(), wide[s.columns].to_numpy() @ s.to_numpy().T
    )
