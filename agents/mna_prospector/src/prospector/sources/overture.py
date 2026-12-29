"""Overture Maps: query a pinned release with DuckDB."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import duckdb
import shapely

from prospector.config import GeographyConfig, OvertureConfig

THEMES = {"place": "places", "division_area": "divisions"}
# Enough names to see whether a domain's listings share one.
NAMES_PER_DOMAIN = 60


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


@dataclass(frozen=True)
class DomainNames:
    """How often a website's domain is listed, and under which names."""

    domain: str
    listings: int
    most_common: str
    sample: list[str]


class Region:
    """The outline of the target region."""

    def __init__(self, wkb: bytes) -> None:
        self._shape = shapely.from_wkb(wkb)
        shapely.prepare(self._shape)

    def contains(self, lon: float, lat: float) -> bool:
        return bool(shapely.contains_xy(self._shape, lon, lat))

    def bounds(self, margin: float = 0) -> dict[str, float]:
        west, south, east, north = self._shape.bounds
        return {
            "west": west - margin,
            "south": south - margin,
            "east": east + margin,
            "north": north + margin,
        }


_IN_BOUNDS = "bbox.xmin BETWEEN $west AND $east AND bbox.ymin BETWEEN $south AND $north"

# The maritime outline includes coastal water, so piers and barrier islands stay inside.
_REGION_QUERY = """
SELECT ST_AsWKB(geometry)
FROM read_parquet({source})
WHERE subtype = 'region' AND country = $country AND region = $region
ORDER BY class = 'maritime' DESC
LIMIT 1
"""

_PLACES_QUERY = f"""
SELECT id AS overture_id,
       names.primary AS name,
       addresses[1].freeform AS address,
       addresses[1].locality AS locality,
       addresses[1].region AS region,
       addresses[1].postcode AS postcode,
       (bbox.ymin + bbox.ymax) / 2 AS lat,
       (bbox.xmin + bbox.xmax) / 2 AS lon,
       taxonomy.primary AS taxonomy_primary,
       coalesce(taxonomy.hierarchy, []) AS taxonomy_hierarchy,
       basic_category,
       operating_status,
       confidence,
       websites[1] AS website,
       coalesce(socials, []) AS socials,
       coalesce(phones, []) AS phones,
       coalesce(list_transform(sources, lambda s: {{{{'dataset': s.dataset, 'license': s.license,
           'record_id': s.record_id, 'property': s.property}}}}), []) AS source_attribution
FROM read_parquet({{source}})
WHERE {_IN_BOUNDS}
  AND names.primary IS NOT NULL
  AND (list_contains($taxonomy, taxonomy.primary)
       OR list_has_any($taxonomy, taxonomy.hierarchy))
"""

# The last two labels of the host, or three for endings such as `.co.uk`.
_DOMAINS_QUERY = f"""
WITH listed AS (
  SELECT id, names.primary AS name,
         lower(regexp_extract(websites[1], '^(?:[a-zA-Z]+://)?([^/:?#]+)', 1)) AS host
  FROM read_parquet({{source}})
  WHERE {_IN_BOUNDS} AND names.primary IS NOT NULL AND addresses[1].country = $country
), named AS (
  SELECT id, name, regexp_extract(
    host, '([^.]+\\.(?:(?:com|co|net|org|gov|edu|ac)\\.)?[^.]+)$', 1) AS domain
  FROM listed
)
SELECT domain, count(*) AS listings, mode(name) AS most_common,
       list(name ORDER BY id)[:{NAMES_PER_DOMAIN}] AS sample
FROM named
WHERE domain <> ''
GROUP BY domain
HAVING count(*) >= $min_listings
ORDER BY domain
"""


def query_region(
    config: OvertureConfig, geography: GeographyConfig, path: str | None = None
) -> bytes:
    """The region's outline as WKB."""
    code = f"{geography.country}-{geography.region}"
    values = {"country": geography.country, "region": code}
    with _query(_REGION_QUERY, config, "division_area", values, path) as result:
        rows = result.fetchall()
    if not rows:
        raise ValueError(f"Overture release {config.release} has no region {code}")
    return bytes(rows[0][0])


def query_domains(
    config: OvertureConfig,
    country: str,
    bounds: Mapping[str, float],
    min_listings: int,
    path: str | None = None,
) -> list[DomainNames]:
    """Every website domain that at least `min_listings` places in the area share."""
    values = {**bounds, "country": country, "min_listings": min_listings}
    with _query(_DOMAINS_QUERY, config, "place", values, path) as result:
        return [DomainNames(*row) for row in result.fetchall()]


def query_places(
    config: OvertureConfig, region: Region, taxonomy: Sequence[str], path: str | None = None
) -> tuple[list[PlaceRecord], dict[str, int]]:
    """Return places in the region, with the count left after each filter."""
    values = {**region.bounds(), "taxonomy": list(taxonomy)}
    with _query(_PLACES_QUERY, config, "place", values, path) as result:
        columns = [column[0] for column in result.description]
        places = [
            PlaceRecord(release=config.release, **dict(zip(columns, row, strict=True)))
            for row in result.fetchall()
        ]
    counts = {"in bounding box and taxonomy": len(places)}
    places = [p for p in places if p.operating_status not in config.excluded_operating_status]
    counts["not known to be closed"] = len(places)
    places = [p for p in places if (p.confidence or 0) >= config.min_confidence]
    counts["confident enough"] = len(places)
    places = [p for p in places if region.contains(p.lon, p.lat)]
    counts["inside the region"] = len(places)
    return places, counts


@contextmanager
def _query(
    query: str, config: OvertureConfig, kind: str, values: Mapping[str, Any], path: str | None
) -> Iterator[duckdb.DuckDBPyConnection]:
    source = (path or config.path).format(release=config.release, theme=THEMES[kind], type=kind)
    connection = duckdb.connect()
    try:
        if source.startswith("s3://"):
            connection.execute("INSTALL httpfs; LOAD httpfs; SET s3_region='us-west-2'")
            # Many downloads run at once, and in Docker some of their DNS lookups fail.
            connection.execute("SET http_retries=10")
        literal = "'" + source.replace("'", "''") + "'"
        yield connection.execute(query.format(source=literal), dict(values))
    finally:
        connection.close()
