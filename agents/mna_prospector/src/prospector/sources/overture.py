"""Overture Maps places: query a pinned release with DuckDB."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb

from prospector.config import GeographyConfig, OvertureConfig

Ring = Sequence[Sequence[float]]
KM_PER_DEGREE = 111.32


@dataclass(frozen=True)
class PlaceRecord:
    overture_id: str
    release: str
    name: str
    address: str | None
    locality: str | None
    region: str | None
    postcode: str | None
    lat: float
    lon: float
    taxonomy_primary: str | None
    taxonomy_hierarchy: list[str]
    basic_category: str | None
    operating_status: str | None
    confidence: float | None
    website: str | None
    socials: list[str]
    phones: list[str]
    source_attribution: list[dict[str, Any]] = field(default_factory=list)


class Boundary:
    """A region's outline. Only outer rings and holes are needed, so no geometry library is."""

    def __init__(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        shapes = [item["geometry"] for item in data["features"]] if "features" in data else [data]
        self._polygons: list[list[Ring]] = []
        for shape in shapes:
            parts = shape["coordinates"]
            self._polygons += parts if shape["type"] == "MultiPolygon" else [parts]

    def contains(self, lon: float, lat: float) -> bool:
        return any(
            _in_ring(lon, lat, rings[0]) and not any(_in_ring(lon, lat, r) for r in rings[1:])
            for rings in self._polygons
        )

    def distance_km(self, lon: float, lat: float) -> float:
        return min(_ring_distance(lon, lat, ring) for rings in self._polygons for ring in rings)


def _in_ring(lon: float, lat: float, ring: Ring) -> bool:
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:], strict=False):
        if (y1 > lat) != (y2 > lat) and lon < (x2 - x1) * (lat - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _ring_distance(lon: float, lat: float, ring: Ring) -> float:
    shrink = math.cos(math.radians(lat))
    best = math.inf
    for (x1, y1), (x2, y2) in zip(ring, ring[1:], strict=False):
        px, py = (lon - x1) * shrink, lat - y1
        dx, dy = (x2 - x1) * shrink, y2 - y1
        length = dx * dx + dy * dy
        along = max(0.0, min(1.0, (px * dx + py * dy) / length)) if length else 0.0
        best = min(best, math.hypot(px - along * dx, py - along * dy))
    return best * KM_PER_DEGREE


def in_region(place: PlaceRecord, geography: GeographyConfig, boundary: Boundary | None) -> bool:
    """The boundary decides. Just outside it, the place's own address must name the region."""
    if boundary is None or boundary.contains(place.lon, place.lat):
        return True
    region = (place.region or "").upper().removeprefix(f"{geography.country}-")
    return (
        region == geography.region.upper()
        and boundary.distance_km(place.lon, place.lat) <= geography.boundary_tolerance_km
    )


_QUERY = """
SELECT id, names.primary, addresses[1].freeform, addresses[1].locality, addresses[1].region,
       addresses[1].postcode, (bbox.ymin + bbox.ymax) / 2, (bbox.xmin + bbox.xmax) / 2,
       taxonomy.primary, taxonomy.hierarchy, basic_category, operating_status, confidence,
       websites[1], socials, phones,
       list_transform(sources, lambda s: {{'dataset': s.dataset, 'license': s.license,
                                      'record_id': s.record_id, 'property': s.property}})
FROM read_parquet({path})
WHERE bbox.xmin BETWEEN $west AND $east
  AND bbox.ymin BETWEEN $south AND $north
  AND names.primary IS NOT NULL
  AND (list_contains($taxonomy, taxonomy.primary)
       OR list_has_any($taxonomy, taxonomy.hierarchy))
"""


def query_places(
    config: OvertureConfig,
    geography: GeographyConfig,
    taxonomy: Sequence[str],
    boundary: Boundary | None,
    path: str | None = None,
) -> tuple[list[PlaceRecord], dict[str, int]]:
    """Return places in the region, with the count left after each filter."""
    source = (path or config.path).format(release=config.release)
    connection = duckdb.connect()
    try:
        if source.startswith("s3://"):
            connection.execute("INSTALL httpfs; LOAD httpfs; SET s3_region='us-west-2'")
        rows = connection.execute(
            _QUERY.format(path="'" + source.replace("'", "''") + "'"),
            {**geography.bbox.model_dump(), "taxonomy": list(taxonomy)},
        ).fetchall()
    finally:
        connection.close()
    places = [
        PlaceRecord(
            overture_id=row[0],
            release=config.release,
            name=row[1],
            address=row[2],
            locality=row[3],
            region=row[4],
            postcode=row[5],
            lat=row[6],
            lon=row[7],
            taxonomy_primary=row[8],
            taxonomy_hierarchy=row[9] or [],
            basic_category=row[10],
            operating_status=row[11],
            confidence=row[12],
            website=row[13],
            socials=row[14] or [],
            phones=row[15] or [],
            source_attribution=row[16] or [],
        )
        for row in rows
    ]
    counts = {"in bounding box and taxonomy": len(places)}
    places = [p for p in places if p.operating_status not in config.excluded_operating_status]
    counts["not known to be closed"] = len(places)
    places = [p for p in places if (p.confidence or 0) >= config.min_confidence]
    counts["confident enough"] = len(places)
    places = [p for p in places if in_region(p, geography, boundary)]
    counts["inside the region"] = len(places)
    return places, counts
