"""Hierarchy aggregation with ``hierarchicalforecast.utils.aggregate``.

Turns bottom-level series plus their metadata into every node of every configured level, the
summing matrix ``S`` and the level tags. Features roll up with their configured ``agg``.

Node ids follow ``aggregate``: level values joined with ``/`` (``S1``, ``S1/S1_2``, ...).
Constant columns such as ``total`` (not part of the bottom level) are handled here: ``aggregate``
requires every level column in the bottom level, so they are prepended to every level for the
call and their prefix is stripped from the ids afterwards (``total/S1`` -> ``S1``), keeping
bottom ids identical to the source ids.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pandas as pd
from hierarchicalforecast.utils import aggregate

from ml_pipelines.forecasting.columns import DS, HIER_LEVEL, ID, Y
from ml_pipelines.forecasting.config import FeatureSpec, HierarchyConfig

logger = logging.getLogger(__name__)

LEVEL_ORDER = "level_order"


def _check_meta(meta: pd.DataFrame, hierarchy: HierarchyConfig) -> pd.DataFrame:
    cols = hierarchy.bottom_columns
    missing = [c for c in cols if c not in meta.columns]
    if missing:
        raise ValueError(
            f"series metadata has no hierarchy column(s) {missing}; levels use {cols}. "
            "Check parameters_hierarchy.yml (per-dataset `datasets.<name>.levels`) and the "
            "dataset's series_meta, or run without the hierarchy (hierarchy.enabled=false)."
        )
    out = meta[[ID, *cols]].astype(str).drop_duplicates(ID)
    expected = out[cols].agg("/".join, axis=1)
    bad = out.loc[out[ID] != expected, ID]
    if len(bad):
        raise ValueError(
            f"bottom unique_ids must be the hierarchy values joined with '/' "
            f"({'/'.join(cols)}); e.g. {bad.head(3).tolist()}"
        )
    return out


def aggregate_hierarchy(
    bottom: pd.DataFrame,
    meta: pd.DataFrame,
    hierarchy: HierarchyConfig,
    features: Sequence[FeatureSpec] = (),
    *,
    with_target: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate ``bottom`` (``unique_id, ds, [y], features``) to every level.

    Returns ``(frame, summing_matrix, tags)``: the long frame for every node (target summed,
    features by ``agg``), ``S`` as a frame (``unique_id`` + one column per bottom id) and the
    tags frame (``unique_id, hier_level, level_order``).
    """
    meta = _check_meta(meta, hierarchy)
    unknown = sorted(set(bottom[ID]) - set(meta[ID]))
    if unknown:
        raise ValueError(f"{len(unknown)} series have no hierarchy metadata, e.g. {unknown[:3]}")
    consts = hierarchy.constant_columns
    names = [f.name for f in features]
    df = bottom[[ID, DS, *([Y] if with_target else []), *names]].merge(meta, on=ID, how="left")
    if not with_target:
        df[Y] = 0.0
    for c in consts:
        df[c] = c
    spec = [consts + [c for c in level if c not in consts] for level in hierarchy.levels]
    exog = {f.name: f.agg for f in features} or None
    # hierarchicalforecast types frames as a narwhals union; we always pass and get pandas
    result = aggregate(cast(Any, df.drop(columns=[ID])), spec, exog_vars=cast(Any, exog))
    frame, s_df, tags = cast(tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]], result)
    frame = frame.rename(columns={f"{f.name}_{f.agg}": f.name for f in features})

    prefix = "/".join(consts) + "/" if consts else ""

    def strip(ids: pd.Series | pd.Index | np.ndarray) -> np.ndarray:
        arr = np.asarray(ids, dtype=object).astype(str)
        if not prefix:
            return arr
        return np.where(np.char.startswith(arr, prefix), np.char.replace(arr, prefix, "", 1), arr)

    frame[ID] = strip(frame[ID])
    s_df = s_df.copy()
    s_df[ID] = strip(s_df[ID])
    s_df.columns = [ID, *(str(c) for c in strip(s_df.columns[1:]))]
    key_to_name = {
        "/".join(s): "/".join(level) for s, level in zip(spec, hierarchy.levels, strict=True)
    }
    tag_frame = pd.concat(
        [
            pd.DataFrame({ID: strip(ids), HIER_LEVEL: key_to_name[key], LEVEL_ORDER: i})
            for i, (key, ids) in enumerate(tags.items())  # one entry per level, not per series
        ],
        ignore_index=True,
    )
    frame[DS] = pd.to_datetime(frame[DS]).astype("datetime64[ns]")
    frame = frame.merge(tag_frame[[ID, HIER_LEVEL]], on=ID, how="left")
    cols = [ID, DS, *([Y] if with_target else []), HIER_LEVEL, *names]
    return (
        frame[cols].sort_values([ID, DS], ignore_index=True),
        s_df.astype({c: float for c in s_df.columns[1:]}),
        tag_frame,
    )


def tags_dict(tags: pd.DataFrame) -> dict[str, np.ndarray]:
    """Tags frame -> the ``{level: ids}`` dict hierarchicalforecast expects (levels in order)."""
    ordered = tags.sort_values([LEVEL_ORDER, ID], kind="stable")
    return {
        str(group[HIER_LEVEL].iloc[0]): group[ID].to_numpy(dtype=object)
        for _, group in ordered.groupby(LEVEL_ORDER, sort=True)  # one group per level
    }
