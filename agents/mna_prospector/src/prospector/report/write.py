"""Write the lead report as a web page, a spreadsheet-friendly CSV and JSON."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from prospector.report.models import SECTIONS, LeadRecord, LeadReport

TEMPLATES = Path(__file__).with_name("templates")

SECTION_TITLES = {
    "recommended": "Recommended",
    "needs_evidence": "Promising, but needs evidence",
    "not_recommended": "Well evidenced, short of the bar",
    "below_bar": "Cannot reach the bar",
    "rejected": "Rejected on a gate",
}
CSV_COLUMNS: tuple[str, ...] = (
    "rank",
    "status",
    "name",
    "website",
    "cities",
    "phones",
    "sites_listed",
    "fit",
    "coverage",
    "fit_floor",
    "fit_ceiling",
    "weak_share",
    "bottom_line",
    "case_against",
    "unknowns",
    "blockers",
    "sources",
    "researched_on",
    "cost_usd",
)


def write_report(report: LeadReport, folder: Path) -> list[Path]:
    """Write all three formats and return their paths."""
    folder.mkdir(parents=True, exist_ok=True)
    page, table, data = folder / "report.html", folder / "leads.csv", folder / "leads.json"
    page.write_text(render_html(report), encoding="utf-8")
    data.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    # The byte order mark makes Excel read the file as UTF-8.
    with table.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(
            {key: _safe_cell(value) for key, value in _csv_row(lead).items()}
            for lead in report.leads
        )
    return [page, table, data]


def render_html(report: LeadReport) -> str:
    """Render the page. Scraped text is escaped, and only web links become links."""
    environment = Environment(
        loader=FileSystemLoader(TEMPLATES),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    environment.filters["web_url"] = web_url
    environment.filters["words"] = lambda value: str(value).replace("_", " ")
    return environment.get_template("report.html.j2").render(
        report=report, sections=[(key, SECTION_TITLES[key]) for key in SECTIONS]
    )


def web_url(value: str | None) -> str | None:
    """A URL that is safe in a link, or None. Autoescaping does not stop `javascript:` links."""
    if value and value.lower().startswith(("http://", "https://")):
        return value
    return None


def _csv_row(lead: LeadRecord) -> dict[str, Any]:
    brief = lead.brief or {}
    challenge = brief.get("challenge") or {}
    points: Sequence[dict[str, Any]] = challenge.get("case_against", [])
    score = lead.score
    return {
        "rank": lead.rank or "",
        "status": lead.status,
        "name": lead.name,
        "website": lead.website or "",
        "cities": "; ".join(sorted({place.locality or "" for place in lead.locations} - {""})),
        "phones": "; ".join(sorted({phone for place in lead.locations for phone in place.phones})),
        "sites_listed": len(lead.locations),
        "fit": "" if score.fit is None else round(score.fit, 1),
        "coverage": round(score.coverage, 2),
        "fit_floor": round(score.fit_floor, 1),
        "fit_ceiling": round(score.fit_ceiling, 1),
        "weak_share": "" if score.weak_share is None else round(score.weak_share, 2),
        "bottom_line": brief.get("bottom_line", {}).get("text", ""),
        "case_against": " | ".join(point["text"] for point in points),
        "unknowns": " | ".join(lead.unknowns),
        "blockers": " | ".join(lead.reasons),
        "sources": " ".join(
            sorted({claim.url for claim in lead.claims if claim.support == "supported"})
        ),
        "researched_on": lead.researched_on,
        "cost_usd": round(lead.cost_usd, 2),
    }


def _safe_cell(value: Any) -> Any:
    """Stop a spreadsheet from running scraped text as a formula."""
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return f"'{value}"
    return value
