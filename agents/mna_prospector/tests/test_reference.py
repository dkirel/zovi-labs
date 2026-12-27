"""Reference data: derived from public sources, stored, and never kept in the repository."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import httpx
import pytest
import shapely
from prospector_world import FIXTURE_CONFIG, NOW, REGION_BOX, make_sessions

import prospector.reference as reference_module
from prospector.config import DEFAULT_CONFIG_DIR, ResolvedConfig, load_config
from prospector.reference import load_reference, sync_reference
from prospector.sources.technologies import parse_technologies

CATEGORIES = {"1": {"name": "Payments"}, "2": {"name": "Scheduling"}, "3": {"name": "Fonts"}}
CATALOGUE: dict[str, dict[str, Any]] = {
    "PayCo": {"cats": [1], "website": "https://payco.com"},
    "Booker": {
        "cats": [2],
        "website": "https://booker.com",
        "scriptSrc": r"\w+\.bookcdn\.com/",
    },
    "Fontly": {"cats": [3], "website": "https://fontly.com"},
}


class Catalogue:
    def __init__(self) -> None:
        self.requests = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        name = request.url.path.removeprefix("/").removesuffix(".json")
        if name == "categories":
            return httpx.Response(200, json=CATEGORIES)
        return httpx.Response(200, json=CATALOGUE if name == "technologies/a" else {})


@pytest.fixture
def overture(tmp_path: Path) -> str:
    """Files shaped like Overture's: one chain, one shared host, one lone site and a region."""
    unrelated = ("Red Door", "Ferry Books", "Sun Dental", "Nile Tailor", "Peak Tires")
    listed = [(f"c{n}", f"Oak Grill {n}", "https://www.oakgrill.com/x", "US") for n in range(30)]
    listed += [(f"h{n}", unrelated[n % 5], f"http://s{n}.links.com", "US") for n in range(10)]
    listed += [(f"f{n}", "Far Grill", "https://fargrill.co.uk", "GB") for n in range(30)]
    listed += [("one", "Lone Cafe", "https://lonecafe.com", "US")]
    west, south, *_ = REGION_BOX
    duckdb.execute(
        f"""COPY (SELECT id, {{'primary': name}} AS names, [site] AS websites,
              [{{'country': country}}] AS addresses,
              {{'xmin': {west} - 0.5, 'ymin': {south} - 0.5}} AS bbox
            FROM (VALUES {",".join(["(?, ?, ?, ?)"] * len(listed))}) t(id, name, site, country))
            TO '{tmp_path}/place.parquet' (FORMAT parquet)""",
        [value for row in listed for value in row],
    )
    land, sea = shapely.box(-98, 30, -97.9, 30.1).wkt, shapely.box(*REGION_BOX).wkt
    duckdb.execute(
        f"""COPY (SELECT 'region' AS subtype, 'US' AS country, 'US-TX' AS region, class,
              shape::GEOMETRY AS geometry
            FROM (VALUES ('land', '{land}'), ('maritime', '{sea}')) t(class, shape))
            TO '{tmp_path}/division_area.parquet' (FORMAT parquet)"""
    )
    return f"{tmp_path}/{{type}}.parquet"


@pytest.fixture
def config() -> ResolvedConfig:
    return load_config("diners", FIXTURE_CONFIG)


def test_sync_derives_everything_once(
    tmp_path: Path, overture: str, config: ResolvedConfig
) -> None:
    sessions = make_sessions(tmp_path / "app.db")
    with pytest.raises(ValueError, match="run `prospector sync` first"):
        load_reference(sessions, config)
    catalogue = Catalogue()

    def sync(refresh: bool = False) -> dict[str, str]:
        return sync_reference(
            sessions,
            config,
            NOW,
            refresh=refresh,
            overture_path=overture,
            transport=httpx.MockTransport(catalogue),
        )

    sync()
    reference = load_reference(sessions, config)
    assert reference.region.contains(-97.5, 30.5)
    assert not reference.region.contains(-96, 30.5)
    chain = reference.chains.find("Anything", "oakgrill.com", reference.shared_hosts)
    assert chain is not None
    assert chain.locations == 30
    assert reference.shared_hosts == {"links.com", *config.sources.fetch.blocked_domains}
    assert {domain: tool.name for domain, tool in reference.tools.items()} == {
        "payco.com": "PayCo",
        "booker.com": "Booker",
        "bookcdn.com": "Booker",
    }

    requests = catalogue.requests
    assert all(result.startswith("up to date") for result in sync().values())
    assert catalogue.requests == requests
    sync(refresh=True)
    assert catalogue.requests == 2 * requests


def test_a_local_sample_never_passes_for_the_full_data(
    tmp_path: Path, overture: str, config: ResolvedConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        reference_module.logger, "warning", lambda text, *args: warnings.append(text % args)
    )
    sessions = make_sessions(tmp_path / "app.db")
    transport = httpx.MockTransport(Catalogue())
    full = config.model_copy(deep=True)
    full.sources.overture.path = overture

    sync_reference(sessions, full, NOW, overture_path=overture, transport=transport)
    load_reference(sessions, full)
    assert len(warnings) == 1
    assert overture in warnings[0]

    outcome = sync_reference(sessions, full, NOW, transport=transport)
    assert outcome["region"] == "fetched"
    assert outcome["domains"].startswith("fetched")
    assert outcome["technologies"].startswith("up to date")
    load_reference(sessions, full)
    assert len(warnings) == 1


def test_an_empty_result_is_not_stored(
    tmp_path: Path, overture: str, config: ResolvedConfig
) -> None:
    place = tmp_path / "place.parquet"
    duckdb.execute(
        f"COPY (SELECT * FROM '{place}' LIMIT 1) TO '{tmp_path}/one.parquet' (FORMAT parquet)"
    )
    (tmp_path / "one.parquet").replace(place)
    sessions = make_sessions(tmp_path / "app.db")
    with pytest.raises(ValueError, match="found no domains"):
        sync_reference(sessions, config, NOW, overture_path=overture)
    with pytest.raises(ValueError, match="domains, technologies"):
        load_reference(sessions, config)


def test_a_domain_names_a_tool_only_when_it_is_clear_which() -> None:
    entries = {
        "Acme": {"cats": [1], "website": "https://acme.com"},
        "Acme Widgets": {"cats": [1], "website": "https://acme.com/widgets"},
        "Left": {"cats": [1], "website": "https://github.com/left"},
        "Right": {"cats": [1], "website": "https://github.com/right"},
        # A path after the host means that the host alone does not show the tool.
        "Chat": {"cats": [1], "scriptSrc": [r"connect\.bignet\.com/chat\.js"]},
        "Tagged": {"cats": [1], "scriptSrc": [r"js\.tagged\.com\;version:1"]},
    }
    found = parse_technologies(entries, {"1": "Payments"}, ["Payments"])
    assert {item.name: item.domains for item in found} == {
        "Acme": ["acme.com"],
        "Tagged": ["tagged.com"],
    }


def test_no_data_files_are_kept_with_the_code() -> None:
    root = Path(__file__).parents[1]
    kept = [
        path.name
        for folder in (DEFAULT_CONFIG_DIR, root / "src", root / "migrations")
        for path in folder.rglob("*")
        if path.suffix in {".csv", ".geojson", ".json", ".jsonl", ".parquet"}
    ]
    assert kept == []
